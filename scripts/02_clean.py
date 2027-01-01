import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk-amd64")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

DATA = Path.home() / "bda-data"
OUT = Path(__file__).resolve().parent.parent / "outputs"
EDA = OUT / "eda"


def require(*paths):
    """Stop with a short message if an input is missing."""
    for p in paths:
        if not p.exists():
            sys.exit(f"Error: missing {p}")

TARGET_USERS = 1_200_000   # hash-sample cap
K_CORE = 5
SEED_MOD = 1000            # users are hashed into 1,000 buckets


def k_core_filter(df, k):
    """Keep users and items with at least k interactions."""
    for i in range(20):
        n_before = df.count()
        uc = df.groupBy("user_id").count().filter(F.col("count") >= k).select("user_id")
        ic = df.groupBy("parent_asin").count().filter(F.col("count") >= k).select("parent_asin")
        nxt = df.join(uc, "user_id", "left_semi").join(ic, "parent_asin", "left_semi").checkpoint()
        n_after = nxt.count()
        print(f"  k-core pass {i + 1}: {n_before:,} -> {n_after:,}", flush=True)
        if n_after == n_before:
            return nxt
        df = nxt
    raise RuntimeError("k-core did not converge in 20 passes")


# AI-assisted (OpenCode), 24 November 2026
def main():
    require(DATA / "reviews.parquet", DATA / "meta.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    EDA.mkdir(parents=True, exist_ok=True)
    spark = (
        SparkSession.builder
        .master("local[5]")
        .appName("02_clean")
        .config("spark.driver.memory", "3g")
        .config("spark.local.dir", str(DATA / "spark-tmp"))  # WSL /tmp is too small for Spark
        .config("spark.sql.shuffle.partitions", "24")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir(str(DATA / "checkpoint"))
    stats = {"generated_utc": datetime.now(timezone.utc).isoformat(), "k_core": K_CORE}

    try:
        r = spark.read.parquet(str(DATA / "reviews.parquet")).select(
            "user_id", "parent_asin", "rating", F.col("timestamp").alias("ts_ms")
        )
        stats["n_raw"] = r.count()

        print("[1/6] Drop nulls + invalid ratings + dedupe (user,item), keep latest", flush=True)
        r = r.dropna(subset=["user_id", "parent_asin", "rating", "ts_ms"])
        r = r.filter((F.col("rating") >= 1.0) & (F.col("rating") <= 5.0))  # two rows have an invalid 0.0 rating
        stats["n_valid_before_dedup"] = r.count()
        w = Window.partitionBy("user_id", "parent_asin").orderBy(F.col("ts_ms").desc())
        (
            r.withColumn("_rn", F.row_number().over(w))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
            .write.mode("overwrite").parquet(str(DATA / "dedup.parquet"))
        )
        r = spark.read.parquet(str(DATA / "dedup.parquet"))
        stats["n_dedup"] = r.count()
        # approximate count sets the 7% sample threshold
        n_users_full = r.agg(F.approx_count_distinct("user_id")).collect()[0][0]
        stats["n_users_full_approx"] = n_users_full

        print("[2/6] Full-data aggregates (for SQL + EDA)", flush=True)
        rating_dist = r.groupBy("rating").count().orderBy("rating")
        per_year = (
            r.withColumn("year", F.year(F.from_unixtime(F.col("ts_ms") / 1000)))
            .groupBy("year").count().orderBy("year")
        )
        activity = r.groupBy("user_id").count()
        activity_hist = (
            activity.groupBy(F.col("count").alias("n_interactions")).count()
            .orderBy("n_interactions")
        )
        rating_dist.write.mode("overwrite").csv(str(EDA / "rating_distribution"), header=True)
        per_year.write.mode("overwrite").csv(str(EDA / "reviews_per_year"), header=True)
        activity_hist.write.mode("overwrite").csv(str(EDA / "user_activity_hist"), header=True)
        rating_dist_rows = rating_dist.collect()
        per_year_rows = per_year.collect()

        print("[3/6] Deterministic user sample", flush=True)
        threshold = max(1, min(SEED_MOD, round(TARGET_USERS / n_users_full * SEED_MOD)))
        (
            r.filter(F.pmod(F.hash("user_id"), SEED_MOD) < threshold)
            .write.mode("overwrite").parquet(str(DATA / "sampled.parquet"))
        )
        s = spark.read.parquet(str(DATA / "sampled.parquet"))
        stats["sample_threshold"] = threshold
        stats["n_sampled"] = s.count()

        print("[4/6] Iterative 5-core filter", flush=True)
        s = k_core_filter(s, K_CORE)
        s.write.mode("overwrite").parquet(str(DATA / "subset.parquet"))
        s = spark.read.parquet(str(DATA / "subset.parquet"))
        stats["n_final"] = s.count()
        stats["n_users_final"] = s.agg(F.countDistinct("user_id")).collect()[0][0]
        stats["n_items_final"] = s.agg(F.countDistinct("parent_asin")).collect()[0][0]
        stats["sparsity"] = 1 - stats["n_final"] / (stats["n_users_final"] * stats["n_items_final"])

        print("[5/6] Temporal leave-one-out split", flush=True)
        w2 = Window.partitionBy("user_id").orderBy(F.col("ts_ms").desc(), F.col("parent_asin"))
        ranked = s.withColumn("_rank", F.row_number().over(w2))
        ranked.filter(F.col("_rank") > 1).drop("_rank").write.mode("overwrite").parquet(str(DATA / "train.parquet"))
        ranked.filter(F.col("_rank") == 1).drop("_rank").write.mode("overwrite").parquet(str(DATA / "test.parquet"))
        train = spark.read.parquet(str(DATA / "train.parquet"))
        test = spark.read.parquet(str(DATA / "test.parquet"))
        stats["n_train"], stats["n_test"] = train.count(), test.count()

        # EDA on the modelled subset joined with product metadata
        meta = spark.read.parquet(str(DATA / "meta.parquet")).select(
            "parent_asin", F.col("title").alias("product_title"), "main_category",
            F.expr("try_element_at(categories, nullif(size(categories), 0))").alias("top_category"),  # most specific category, null-safe
            F.expr("try_cast(price as double)").alias("price"),  # junk price strings become NULL
        )
        jm = s.join(F.broadcast(meta), "parent_asin", "left")
        top_cat = (
            jm.groupBy("top_category").agg(F.count("*").alias("n_reviews"), F.avg("rating").alias("avg_rating"))
            .orderBy(F.desc("n_reviews")).limit(20)
        )
        top_cat.write.mode("overwrite").csv(str(EDA / "top_categories"), header=True)
        price_rating = (
            jm.filter(F.col("price").isNotNull() & (F.col("price") > 0) & (F.col("price") < 2000))
            .withColumn("price_bucket", F.floor(F.col("price") / 25) * 25)
            .groupBy("price_bucket").agg(F.count("*").alias("n_reviews"), F.avg("rating").alias("avg_rating"))
            .orderBy("price_bucket")
        )
        price_rating.write.mode("overwrite").csv(str(EDA / "price_vs_rating"), header=True)

        print("[6/6] SQLite load", flush=True)
        db = sqlite3.connect(str(DATA / "bda.sqlite"))
        db.executescript("""
            DROP TABLE IF EXISTS ratings;
            DROP TABLE IF EXISTS rating_distribution_full;
            DROP TABLE IF EXISTS reviews_per_year_full;
            CREATE TABLE ratings (
                user_id TEXT NOT NULL, parent_asin TEXT NOT NULL,
                rating REAL NOT NULL, ts_ms INTEGER NOT NULL, split TEXT NOT NULL
            );
            CREATE TABLE rating_distribution_full (rating REAL, n INTEGER);
            CREATE TABLE reviews_per_year_full (year INTEGER, n INTEGER);
        """)
        for row in train.select("user_id", "parent_asin", "rating", "ts_ms").toLocalIterator():
            db.execute("INSERT INTO ratings VALUES (?,?,?,?, 'train')", tuple(row))
        for row in test.select("user_id", "parent_asin", "rating", "ts_ms").toLocalIterator():
            db.execute("INSERT INTO ratings VALUES (?,?,?,?, 'test')", tuple(row))
        db.executemany("INSERT INTO rating_distribution_full VALUES (?,?)",
                       [(row["rating"], row["count"]) for row in rating_dist_rows])
        db.executemany("INSERT INTO reviews_per_year_full VALUES (?,?)",
                       [(row["year"], row["count"]) for row in per_year_rows])
        db.execute("CREATE INDEX idx_ratings_user ON ratings(user_id)")
        db.execute("CREATE INDEX idx_ratings_item ON ratings(parent_asin)")
        db.commit()
        stats["sqlite_rows"] = db.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
        db.close()

        (OUT / "clean_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2), flush=True)
        print("CLEAN_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()