suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(readr)
  library(tidyr)
  library(scales)
})

# Run from the project root.
out_dir <- "outputs"
fig_dir <- file.path(out_dir, "figures")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

read_spark_csv <- function(name) {
  d <- file.path(out_dir, "eda", name)
  if (!dir.exists(d)) return(NULL)
  f <- list.files(d, pattern = "^part-.*\\.csv$", full.names = TRUE)
  if (length(f) == 0) return(NULL)
  read_csv(f, show_col_types = FALSE)
}

theme_set(theme_minimal(base_size = 12))
SRC <- "Source: Amazon Reviews 2023 (McAuley Lab, UCSD), Electronics category"
save <- function(p, name, w = 8, h = 5) {
  ggsave(file.path(fig_dir, name), p, width = w, height = h, dpi = 300)
  message("saved ", name)
}

# AI-assisted (OpenCode), 24 November 2026
# 1. Rating distribution (full dataset)
d <- read_spark_csv("rating_distribution")
if (!is.null(d)) {
  d <- d %>% mutate(pct = count / sum(count))
  save(
    ggplot(d, aes(factor(rating), count)) +
      geom_col(fill = "#2c7fb8") +
      geom_text(aes(label = percent(pct, accuracy = 0.1)), vjust = -0.4, size = 3.5) +
      scale_y_continuous(labels = comma, expand = expansion(mult = c(0, 0.08))) +
      labs(title = "Rating distribution — 43.4M deduplicated Electronics reviews",
           x = "Star rating", y = "Number of reviews", caption = SRC),
    "01_rating_distribution.png")
}

# 2. Review volume over time (full dataset)
d <- read_spark_csv("reviews_per_year")
if (!is.null(d)) {
  d <- d %>% filter(year >= 1996, year <= 2023)
  save(
    ggplot(d, aes(year, count)) +
      geom_line(color = "#2c7fb8") + geom_point(color = "#2c7fb8", size = 1.8) +
      scale_y_continuous(labels = comma) +
      labs(title = "Electronics review volume over time",
           x = "Year", y = "Reviews per year", caption = SRC),
    "02_reviews_per_year.png")
}

# 3. User activity long tail (full dataset)
d <- read_spark_csv("user_activity_hist")
if (!is.null(d)) {
  save(
    ggplot(d, aes(n_interactions, count)) +
      geom_point(color = "#d95f0e", size = 1.5, alpha = 0.7) +
      scale_x_log10(labels = comma) + scale_y_log10(labels = comma) +
      labs(title = "Long tail of user activity (deduplicated full dataset)",
           subtitle = "Most users review only a handful of products; a few are extremely active",
           x = "Interactions per user (log scale)", y = "Number of users (log scale)",
           caption = SRC),
    "03_user_activity_hist.png")
}

# 4. Top categories (modelled subset)
d <- read_spark_csv("top_categories")
if (!is.null(d)) {
  d <- d %>% filter(!is.na(top_category)) %>% slice_max(n_reviews, n = 15)
  save(
    ggplot(d, aes(reorder(top_category, n_reviews), n_reviews)) +
      geom_col(aes(fill = avg_rating)) +
      scale_fill_gradient(low = "#fdae61", high = "#2c7fb8", name = "Avg rating") +
      scale_y_continuous(labels = comma) +
      coord_flip() +
      labs(title = "Top 15 product categories in the modelled subset",
           x = NULL, y = "Number of reviews", caption = SRC),
    "04_top_categories.png", w = 9, h = 6)
}

# 5. Price vs average rating (modelled subset)
d <- read_spark_csv("price_vs_rating")
if (!is.null(d)) {
  save(
    ggplot(d, aes(price_bucket, avg_rating)) +
      geom_point(aes(size = n_reviews), color = "#2c7fb8", alpha = 0.7) +
      geom_smooth(se = FALSE, color = "#d95f0e", linewidth = 0.8) +
      scale_size_continuous(labels = comma, name = "Reviews") +
      labs(title = "Average rating by product price bucket",
           x = "Price bucket (USD, $25 bins)", y = "Average rating", caption = SRC),
    "05_price_vs_rating.png")
}

# 6. Model comparison (ALS vs baselines)
d <- read_spark_csv("model_comparison")
if (!is.null(d)) {
  d <- d %>% select(model, `recall@10`, `precision@10`, `ndcg@10`) %>%
    pivot_longer(-model, names_to = "metric", values_to = "value")
  save(
    ggplot(d, aes(model, value, fill = metric)) +
      geom_col(position = position_dodge(width = 0.7), width = 0.65) +
      geom_text(aes(label = sprintf("%.4f", value)),
                position = position_dodge(width = 0.7), vjust = -0.4, size = 3) +
      scale_fill_brewer(palette = "Set2") +
      scale_x_discrete(labels = \(x) gsub(" \\(.*\\)", "", x)) +
      scale_y_continuous(expand = expansion(mult = c(0, 0.1))) +
      labs(title = "Recommendation quality: ALS vs baselines (top-10, leave-one-out)",
           x = NULL, y = "Metric value", fill = NULL, caption = SRC),
    "06_model_comparison.png", w = 9)
}

# 7. ALS hyperparameter grid
d <- read_spark_csv("als_grid")
if (!is.null(d)) {
  d <- d %>% filter(implicit)
  save(
    ggplot(d, aes(factor(rank), factor(regParam), fill = `ndcg@10`)) +
      geom_tile(color = "white") +
      geom_text(aes(label = sprintf("%.4f", `ndcg@10`)), size = 4) +
      scale_fill_gradient(low = "#deebf7", high = "#2c7fb8", name = "NDCG@10") +
      labs(title = "ALS grid search — NDCG@10 by rank and regularisation",
           x = "Latent factor rank", y = "regParam", caption = SRC),
    "07_als_grid.png", w = 7, h = 5)
}

# 8. Sentiment model: most predictive terms
d <- read_spark_csv("text_top_terms")
if (!is.null(d)) {
  d <- d %>% group_by(polarity) %>% slice_max(abs(coefficient), n = 15) %>% ungroup()
  save(
    ggplot(d, aes(reorder(term, coefficient), coefficient, fill = polarity)) +
      geom_col() + coord_flip() +
      scale_fill_manual(values = c(positive = "#2c7fb8", negative = "#d95f0e")) +
      labs(title = "Most predictive terms in the review-text sentiment model",
           subtitle = "Logistic-regression coefficients on TF-IDF features",
           x = NULL, y = "Coefficient", fill = NULL, caption = SRC),
    "08_text_top_terms.png", w = 8, h = 7)
}

# 9. Review length by rating (text sample)
d <- read_spark_csv("text_length_hist")
if (!is.null(d)) {
  save(
    ggplot(d, aes(length_bucket, count, color = factor(rating))) +
      geom_line(linewidth = 0.9) +
      scale_y_continuous(labels = comma) +
      scale_color_brewer(palette = "Spectral", name = "Rating") +
      labs(title = "Review length distribution by star rating (sampled reviews)",
           x = "Review length (words, 25-word bins, capped at 300)", y = "Number of reviews",
           caption = SRC),
    "09_text_length_hist.png")
}

message("PLOTS_DONE")