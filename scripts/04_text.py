import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk-amd64")
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import CountVectorizer, IDF, RegexTokenizer, StopWordsRemover
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

DATA = Path.home() / "bda-data"
OUT = Path(__file__).resolve().parent.parent / "outputs"
EDA = OUT / "eda"

TARGET_SAMPLE = 200_000


def require(*paths):
    """Stop with a short message if an input is missing."""
    for p in paths:
        if not p.exists():
            sys.exit(f"Error: missing {p}")


# AI-assisted (OpenCode), 24 November 2026
def main():
    require(DATA / "reviews.parquet")
    OUT.mkdir(parents=True, exist_ok=True)
    EDA.mkdir(parents=True, exist_ok=True)
    spark = (
        SparkSession.builder
        .master("local[5]")
        .appName("04_text")
        .config("spark.driver.memory", "3g")
        .config("spark.local.dir", str(DATA / "spark-tmp"))  # WSL /tmp is too small for Spark
        .config("spark.sql.shuffle.partitions", "24")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    results = {"generated_utc": datetime.now(timezone.utc).isoformat()}

    try:
        print("[1/4] Sampling reviews with text", flush=True)
        r = spark.read.parquet(str(DATA / "reviews.parquet")).select(
            "user_id", "parent_asin", "rating", "text")
        n_total = r.count()
        thr = max(1, round(TARGET_SAMPLE / n_total * 1000))
        base = (
            r.filter(F.pmod(F.hash("user_id", "parent_asin"), 1000) < thr)
            .filter(F.col("text").isNotNull() & (F.trim(F.col("text")) != ""))
            .withColumn("n_words", F.size(F.split(F.col("text"), r"\s+")))
            .persist()
        )
        df = (
            base.filter(F.col("rating") != 3.0)
            .withColumn("label", (F.col("rating") >= 4.0).cast("double"))
            .persist()
        )
        results["n_sampled"] = df.count()
        results["n_positive"] = df.filter(F.col("label") == 1.0).count()
        results["n_negative"] = results["n_sampled"] - results["n_positive"]

        # EDA of review length by rating, including 3-star
        lengths = (
            base.withColumn("length_bucket", F.least(F.floor(F.col("n_words") / 25) * 25, F.lit(300)))
            .groupBy("rating", "length_bucket").count()
        )
        lengths.write.mode("overwrite").csv(str(EDA / "text_length_hist"), header=True)

        print("[2/4] Fit TF-IDF + logistic regression pipeline", flush=True)
        train, test = df.randomSplit([0.8, 0.2], seed=42)
        tok = RegexTokenizer(inputCol="text", outputCol="words", pattern=r"[^a-zA-Z']+", minTokenLength=2)
        stop = StopWordsRemover(inputCol="words", outputCol="filtered")
        cv = CountVectorizer(inputCol="filtered", outputCol="tf", vocabSize=50000, minDF=5)
        idf = IDF(inputCol="tf", outputCol="features")
        lr = LogisticRegression(maxIter=20, regParam=0.01, elasticNetParam=0.0)
        pipeline = Pipeline(stages=[tok, stop, cv, idf, lr])
        model = pipeline.fit(train)

        print("[3/4] Evaluate", flush=True)
        pred = model.transform(test).persist()
        acc = MulticlassClassificationEvaluator(metricName="accuracy").evaluate(pred)
        f1 = MulticlassClassificationEvaluator(metricName="f1").evaluate(pred)
        auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
        cm = {(row["label"], row["prediction"]): row["count"]
              for row in pred.groupBy("label", "prediction").count().collect()}
        results["metrics"] = {
            "accuracy": acc, "f1_weighted": f1, "auc": auc,
            "n_test": pred.count(),
            "confusion_matrix": {f"label={k[0]}_pred={k[1]}": v for k, v in cm.items()},
        }
        model.write().overwrite().save(str(DATA / "text_model"))

        print("[4/4] Top terms by coefficient", flush=True)
        vocab = model.stages[2].vocabulary
        coeffs = model.stages[4].coefficients.toArray()
        order = sorted(range(len(coeffs)), key=lambda i: coeffs[i])
        rows = ([{"term": vocab[i], "coefficient": float(coeffs[i]), "polarity": "negative"} for i in order[:25]]
                + [{"term": vocab[i], "coefficient": float(coeffs[i]), "polarity": "positive"} for i in order[-25:]])
        spark.createDataFrame(rows).write.mode("overwrite").csv(str(EDA / "text_top_terms"), header=True)

        (OUT / "text_metrics.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2), flush=True)
        print("TEXT_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()