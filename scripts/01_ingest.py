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
from pyspark.sql.types import (
    ArrayType, BooleanType, DoubleType, LongType, StringType, StructField, StructType,
)

DATA = Path.home() / "bda-data"
OUT = Path(__file__).resolve().parent.parent / "outputs"


def require(*paths):
    """Stop with a short message if an input is missing."""
    for p in paths:
        if not p.exists():
            sys.exit(f"Error: missing {p}")

# Explicit schemas skip Spark's slow schema-inference pass.
REVIEWS_SCHEMA = StructType([
    StructField("user_id", StringType()),
    StructField("parent_asin", StringType()),
    StructField("rating", DoubleType()),
    StructField("timestamp", LongType()),          # milliseconds since epoch
    StructField("verified_purchase", BooleanType()),
    StructField("helpful_vote", LongType()),
    StructField("title", StringType()),
    StructField("text", StringType()),
])

META_SCHEMA = StructType([
    StructField("parent_asin", StringType()),
    StructField("title", StringType()),
    StructField("main_category", StringType()),
    StructField("categories", ArrayType(StringType())),
    StructField("price", StringType()),           
    StructField("average_rating", DoubleType()),
    StructField("rating_number", LongType()),
    StructField("store", StringType()),
])


# AI-assisted (OpenCode), 24 November 2026
def main():
    require(DATA / "Electronics.jsonl.gz", DATA / "meta_Electronics.jsonl.gz")
    OUT.mkdir(parents=True, exist_ok=True)
    spark = (
        SparkSession.builder
        .master("local[5]")
        .appName("01_ingest")
        .config("spark.driver.memory", "3g")
        .config("spark.local.dir", str(DATA / "spark-tmp"))  # WSL /tmp is too small for Spark
        .config("spark.sql.shuffle.partitions", "24")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    stats = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "spark_version": spark.version,
        "source": "Amazon Reviews 2023 (McAuley Lab, UCSD), Electronics category",
        "source_url": "https://amazon-reviews-2023.github.io/",
    }

    try:
        print("[1/4] Parsing reviews archive -> reviews.parquet (single pass, ~15-25 min)", flush=True)
        reviews = spark.read.schema(REVIEWS_SCHEMA).json(str(DATA / "Electronics.jsonl.gz"))
        reviews.write.mode("overwrite").parquet(str(DATA / "reviews.parquet"))

        print("[2/4] Parsing metadata archive -> meta.parquet", flush=True)
        meta = spark.read.schema(META_SCHEMA).json(str(DATA / "meta_Electronics.jsonl.gz"))
        meta.write.mode("overwrite").parquet(str(DATA / "meta.parquet"))

        print("[3/4] Computing full-dataset statistics from Parquet", flush=True)
        r = spark.read.parquet(str(DATA / "reviews.parquet"))
        agg = r.agg(
            F.count("*").alias("n_reviews"),
            F.countDistinct("user_id").alias("n_users"),
            F.countDistinct("parent_asin").alias("n_items"),
            F.min("timestamp").alias("ts_min_ms"),
            F.max("timestamp").alias("ts_max_ms"),
            F.sum(F.col("verified_purchase").cast("long")).alias("n_verified"),
            F.sum((F.col("text").isNull() | (F.trim(F.col("text")) == "")).cast("long")).alias("n_empty_text"),
        ).collect()[0].asDict()
        stats["reviews"] = agg
        stats["reviews"]["rating_distribution"] = {
            str(row["rating"]): row["count"]
            for row in r.groupBy("rating").count().orderBy("rating").collect()
        }
        m = spark.read.parquet(str(DATA / "meta.parquet"))
        stats["meta"] = m.agg(
            F.count("*").alias("n_products"),
            F.approx_count_distinct("parent_asin").alias("n_parent_asin_approx"),
        ).collect()[0].asDict()

        print("[4/4] Writing outputs/ingest_stats.json", flush=True)
        (OUT / "ingest_stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2), flush=True)
        print("INGEST_OK", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()