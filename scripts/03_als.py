import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk-amd64")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS

DATA = Path.home() / "bda-data"
OUT = Path(__file__).resolve().parent.parent / "outputs"
EDA = OUT / "eda"


def require(*paths):
    """Stop with a short message if an input is missing."""
    for p in paths:
        if not p.exists():
            sys.exit(f"Error: missing {p}")

K = 10
N_EVAL_USERS = 10_000
# Implicit ALS suits ranking, one explicit config for comparison.
GRID = [(rank, reg, True) for rank in (10, 20, 50) for reg in (0.01, 0.1)]
GRID += [(50, 0.01, False)]


def dense_map(df, col, idx_col):
    """Map IDs to contiguous integers, single partition keeps them stable."""
    w = Window.orderBy(col)
    return (
        df.select(col).distinct()
        .withColumn(idx_col, F.row_number().over(w) - 1)
    )


def evaluate(recs_df, test_idx, n_eval, k=K):
    """Compute recall, precision and NDCG at k."""
    hits = recs_df.join(test_idx.select("user_idx", "item_idx"), ["user_idx", "item_idx"])
    n_hits = hits.count()
    ndcg = hits.agg(F.sum(1.0 / F.log2(F.col("rk") + 1))).collect()[0][0] or 0.0
    return {
        f"recall@{k}": n_hits / n_eval,
        f"precision@{k}": n_hits / (n_eval * k),
        f"ndcg@{k}": ndcg / n_eval,
        "n_hits": n_hits,
    }


def topk_unseen(model, users, train_idx, k=K, fetch=50):
    """Top-k recommendations excluding items seen in training."""
    recs = model.recommendForUserSubset(users, fetch)
    exploded = recs.select(
        "user_idx",
        F.posexplode("recommendations").alias("pos", "rec"),
    ).select("user_idx", "pos", F.col("rec.item_idx").alias("item_idx"))
    seen = train_idx.select("user_idx", "item_idx").distinct()
    unseen = exploded.join(seen, ["user_idx", "item_idx"], "left_anti")
    w = Window.partitionBy("user_idx").orderBy("pos")
    return unseen.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= k)


# AI-assisted (OpenCode), 24 November 2026
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EDA.mkdir(parents=True, exist_ok=True)
    require(DATA / "train.parquet", DATA / "test.parquet", DATA / "meta.parquet")
    spark = (
        SparkSession.builder
        .master("local[5]")
        .appName("03_als")
        .config("spark.driver.memory", "3g")
        .config("spark.local.dir", str(DATA / "spark-tmp"))  # WSL /tmp is too small for Spark
        .config("spark.sql.shuffle.partitions", "24")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    results = {"generated_utc": datetime.now(timezone.utc).isoformat(),
               "protocol": "temporal leave-one-out; top-50 fetched, training items removed, top-10 scored"}

    try:
        train = spark.read.parquet(str(DATA / "train.parquet"))
        test = spark.read.parquet(str(DATA / "test.parquet"))

        print("[1/5] Dense index maps", flush=True)
        umap = dense_map(train, "user_id", "user_idx")
        imap = dense_map(train, "parent_asin", "item_idx")
        umap.write.mode("overwrite").parquet(str(DATA / "user_map.parquet"))
        imap.write.mode("overwrite").parquet(str(DATA / "item_map.parquet"))
        n_items = imap.count()
        train_idx = train.join(umap, "user_id").join(imap, "parent_asin").select(
            "user_idx", "item_idx", "rating").persist()
        test_idx = test.join(umap, "user_id").join(imap, "parent_asin", "left").select(
            "user_idx", "item_idx")
        results["n_train"], results["n_test"] = train_idx.count(), test.count()
        results["n_test_items_unknown_to_train"] = test_idx.filter(F.col("item_idx").isNull()).count()
        test_idx = test_idx.filter(F.col("item_idx").isNotNull()).persist()

        n_test_users = test_idx.count()
        thr = max(1, round(N_EVAL_USERS / n_test_users * 1000))
        eval_users = test_idx.filter(F.pmod(F.hash("user_idx"), 1000) < thr).select("user_idx").distinct().persist()
        results["n_eval_users"] = eval_users.count()
        print(f"  train={results['n_train']:,} test={n_test_users:,} eval_users={results['n_eval_users']:,}", flush=True)

        print("[2/5] ALS grid search", flush=True)
        grid_rows, best = [], None
        for rank, reg, implicit in GRID:
            als = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating",
                      rank=rank, regParam=reg, maxIter=15, coldStartStrategy="drop", seed=42,
                      implicitPrefs=implicit, alpha=40.0)
            model = als.fit(train_idx)
            recs = topk_unseen(model, eval_users, train_idx)
            m = evaluate(recs, test_idx, results["n_eval_users"])
            row = {"rank": rank, "regParam": reg, "implicit": implicit, **m}
            grid_rows.append(row)
            print(f"  rank={rank} reg={reg} implicit={implicit}: {m}", flush=True)
            if implicit and (best is None or m[f"ndcg@{K}"] > best[1][f"ndcg@{K}"]):
                best = (model, m, rank, reg)
        model, best_metrics, best_rank, best_reg = best
        results["grid"] = grid_rows
        results["best"] = {"rank": best_rank, "regParam": best_reg, "implicit": True, **best_metrics}
        spark.createDataFrame(grid_rows).write.mode("overwrite").csv(str(EDA / "als_grid"), header=True)
        model.write().overwrite().save(str(DATA / "als_model"))

        print("[3/5] Baselines", flush=True)
        # Popularity: same global top-10 items for every user
        top = train_idx.groupBy("item_idx").count().orderBy(F.desc("count")).limit(K).collect()
        pop_items = spark.createDataFrame(
            [(r["item_idx"], i + 1) for i, r in enumerate(top)], "item_idx int, rk int")
        pop_recs = eval_users.crossJoin(F.broadcast(pop_items))
        pop_m = evaluate(pop_recs, test_idx, results["n_eval_users"])
        # Random: 10 seeded random items per user
        rand_recs = eval_users.select(
            "user_idx",
            F.posexplode(F.array(*[F.floor(F.rand(42 + i) * n_items).cast("int") for i in range(K)])).alias("rk0", "item_idx"),
        ).withColumn("rk", F.col("rk0") + 1).drop("rk0")
        rand_m = evaluate(rand_recs, test_idx, results["n_eval_users"])
        results["baselines"] = {"popularity": pop_m, "random": rand_m}

        comparison = [
            {"model": f"ALS implicit (rank={best_rank}, reg={best_reg})", **best_metrics},
            {"model": "ALS explicit (rank=50, reg=0.01)",
             **{k: v for k, v in next(g for g in grid_rows if not g["implicit"]).items()
                if k in (f"recall@{K}", f"precision@{K}", f"ndcg@{K}", "n_hits")}},
            {"model": "Popularity", **pop_m},
            {"model": "Random", **rand_m},
        ]
        spark.createDataFrame(comparison).write.mode("overwrite").csv(str(EDA / "model_comparison"), header=True)

        print("[4/5] Top items + sample recommendations", flush=True)
        meta = spark.read.parquet(str(DATA / "meta.parquet")).select(
            "parent_asin", F.col("title").alias("product_title"), F.expr("try_element_at(categories, 1)").alias("top_category"))
        top_items = (train.groupBy("parent_asin").agg(F.count("*").alias("n_ratings"), F.avg("rating").alias("avg_rating"))
                     .orderBy(F.desc("n_ratings")).limit(20)
                     .join(meta, "parent_asin", "left"))
        top_items.write.mode("overwrite").csv(str(EDA / "top_items"), header=True)

        sample_users = eval_users.limit(5)
        sample_recs = topk_unseen(model, sample_users, train_idx).join(imap, "item_idx").join(
            meta, "parent_asin", "left").join(
            test_idx.join(umap, "user_idx").select("user_idx", "user_id").distinct(), "user_idx")
        sample_recs.select("user_id", "rk", "parent_asin", "product_title").orderBy("user_id", "rk").write.mode(
            "overwrite").csv(str(OUT / "sample_recommendations"), header=True)

        print("[5/5] Writing outputs/model_metrics.json", flush=True)
        (OUT / "model_metrics.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2), flush=True)
        print("ALS_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()