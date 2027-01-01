# Spark recommendation pipeline for Amazon Electronics

A five-stage Apache Spark pipeline over 43.9 million Amazon reviews (about 22 GB of JSON). It recommends products and reads sentiment from review text.

**[Open the live dashboard](https://nurhazziqah.netlify.app/bigdata-dashboard)** · [Portfolio](https://nurhazziqah.netlify.app)

**Group project** of four students for KD44103 Big Data Analytics, Universiti Malaysia Sabah. **My part:** the R charts, the interactive dashboard and the slides. My teammates built the ingestion and cleaning, the recommendation model and the sentiment model.

## Results

| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Implicit ALS (rank 10) | 0.0206 | 0.0102 |
| Popularity baseline | 0.0204 | 0.0099 |
| Explicit ALS | 0.0013 | 0.0005 |
| Random baseline | 0.0003 | 0.0001 |

- Implicit ALS is about 70 times better than random, but level with simply recommending best-sellers.
- The sentiment model (TF-IDF and logistic regression) reaches 91.4% accuracy and an AUC of 0.94. Always guessing "positive" gives 81.4%.

![Model comparison](outputs/figures/06_model_comparison.png)

## Files

| Path | What it is |
|---|---|
| `scripts/` | The pipeline: ingest, clean, recommend, sentiment, charts |
| `outputs/` | Metrics and figures |
| `dashboard_interactive.Rmd` | Dashboard source. Its helper script `plot_charts.R` is not included, so use the live version |
| `PIPELINE.md` | Setup and run order |

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego. The raw data is not included.
