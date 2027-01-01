# Amazon Electronics Reviews — End-to-End Big Data Analytics Pipeline

KD44103 Big Data Analytics, Group Assignment (Topic C — E-Commerce Recommendation System).
Dataset: [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), Electronics category
(~43.9M reviews, ~22 GB uncompressed).

## Data types covered (CLO 3)

| Type | Where |
|---|---|
| Semi-structured | Raw JSONL archives (reviews + product metadata) |
| Structured | Flattened ratings table in SQLite + Parquet |
| Unstructured | Free-text review bodies (TF-IDF + sentiment classification) |

## Pipeline

```
raw .gz JSONL ──01_ingest──▶ Parquet ──02_clean──▶ subset/train/test + SQLite
                                                   │
                          ┌────────────────────────┼──────────────────────┐
                          ▼                        ▼                      ▼
                    03_als (SparkML ALS      04_text (TF-IDF +       05_plots.R
                    vs baselines, P/R/NDCG)  logistic sentiment)     (ggplot2 figures)
                          └────────────────────────┴──────────────────────┘
                                                   ▼
                                        dashboard.Rmd ──▶ HTML
```

## Environment

- WSL2 Ubuntu, Python 3.14, OpenJDK 21, R ≥ 4.5
- Python deps: `requirements.txt` (PySpark 4.3, pandas, pyarrow, numpy)
- PySpark prints a pandas 3 support warning, which is harmless here
- R deps: `ggplot2 dplyr tidyr readr scales rmarkdown knitr jsonlite`

```bash
python3.14 -m venv ~/bda-venv
~/bda-venv/bin/pip install -r requirements.txt
sudo apt install -y openjdk-21-jre-headless r-base-core \
  r-cran-ggplot2 r-cran-dplyr r-cran-tidyr r-cran-readr r-cran-scales \
  r-cran-rmarkdown r-cran-knitr r-cran-jsonlite
```

## Data placement

Raw archives live at `~/bda-data/*.jsonl.gz` (copied to the WSL-native disk for speed).
All derived Parquet, the SQLite DB, and fitted models also live under `~/bda-data/`.
Scripts write report outputs to `outputs/` in this project folder.

## Run order (from the project root)

```bash
export JAVA_HOME=/path/to/java-21   # e.g. /usr/lib/jvm/java-21-openjdk-amd64 on Ubuntu
# Rscript must be on PATH (add your R install's bin folder if needed)
~/bda-venv/bin/python scripts/01_ingest.py   # one-time raw parse  (~15-25 min)
~/bda-venv/bin/python scripts/02_clean.py    # dedupe, 5-core, split, SQLite, EDA
~/bda-venv/bin/python scripts/03_als.py      # ALS grid + baselines + metrics
~/bda-venv/bin/python scripts/04_text.py     # TF-IDF sentiment
Rscript scripts/05_plots.R                   # ggplot2 figures -> outputs/figures
Rscript -e "rmarkdown::render('dashboard.Rmd')"   # HTML dashboard
```

Each stage reads the previous stage's Parquet/CSV, never the raw archives, so
re-running any downstream stage is cheap. `05_plots.R` skips any figure whose
input CSV is not present yet.

## Key outputs

- `outputs/ingest_stats.json`, `clean_stats.json`, `model_metrics.json`, `text_metrics.json`
- `outputs/eda/*.csv` — aggregates consumed by the R figures
- `outputs/figures/*.png` — publication-quality plots (300 dpi)
- `outputs/sample_recommendations.csv`
- `dashboard.html` — knitted results dashboard

## Results (verified run, 2026-11-24)

Full data: 43,886,944 reviews → dedupe 43,365,424 → 7% user sample 3,041,314 →
5-core subset **554,251 interactions / 64,136 users / 33,923 items** (99.97% sparse).
Train 490,115 / test 64,136 (temporal leave-one-out).

| Model | Recall@10 | Precision@10 | NDCG@10 |
|---|---|---|---|
| **ALS implicit (rank=10, reg=0.1)** | **0.0206** | **0.00206** | **0.0102** |
| Popularity | 0.0204 | 0.00204 | 0.0099 |
| ALS explicit (rank=50, reg=0.01) | 0.0013 | 0.00013 | 0.0005 |
| Random | 0.0003 | 0.00003 | 0.0001 |

Evaluation ranks against the full 33,923-item catalogue (no negative sampling),
which is why absolute values are low; implicit ALS beats popularity on all three
metrics, while explicit-rating ALS collapses on the 5-star-skewed data.

Review-text sentiment (TF-IDF + logistic regression, 204,474 sampled reviews):
**accuracy 91.4%, weighted F1 0.910, AUC 0.939** on 40,549 held-out reviews.

## Modelling protocol

- **Subset:** deterministic user hash-sample, then iterative 5-core filter
  (users and items with ≥5 interactions). Keeps ALS inside a 6 GB WSL budget.
- **Split:** temporal leave-one-out — each user's most recent interaction is the test item.
- **Evaluation:** top-50 fetched, training-seen items removed, top-10 scored;
  precision@10, recall@10, NDCG@10 on ~10,000 sampled test users.
- **Baselines:** global popularity and seeded random.
- **Sentiment:** rating ≥4 positive, ≤2 negative (rating 3 dropped); 80/20 split, seed 42.
