#!/usr/bin/env Rscript
# Main execution script for housing price prediction project in R

script_path <- NULL
args <- commandArgs(trailingOnly = FALSE)
for (arg in args) {
  if (startsWith(arg, "--file=")) {
    script_path <- sub("^--file=", "", arg)
    break
  }
}
if (is.null(script_path)) {
  script_path <- "main.R"
}
script_dir <- dirname(normalizePath(script_path))

required_packages <- c("MASS", "randomForest", "gbm", "rpart", "ggplot2")
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org", Ncpus = 2)
  }
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}

# Load configuration
source(file.path(script_dir, "config.R"))

# Ensure portfolio directories exist
if (!dir.exists(PORTFOLIO_ROOT)) dir.create(PORTFOLIO_ROOT, recursive = TRUE)
if (!dir.exists(PORTFOLIO_R_DIR)) dir.create(PORTFOLIO_R_DIR, recursive = TRUE)
if (!dir.exists(PORTFOLIO_SHARED_DIR)) dir.create(PORTFOLIO_SHARED_DIR, recursive = TRUE)

# Load all modules
source(file.path(script_dir, "data_loader.R"))
source(file.path(script_dir, "preprocessing.R"))
source(file.path(script_dir, "models.R"))
source(file.path(script_dir, "evaluation.R"))

# ==================== STEP 1: LOAD DATA ====================
cat("\n[STEP 1] Loading dataset...\n")
dataset <- load_boston_housing()
X <- dataset$X
y <- dataset$y
feature_names <- dataset$feature_names

print_dataset_info(X, y)

# ==================== STEP 2: DATA PREPROCESSING ====================
cat("[STEP 2] Preprocessing data...\n")

# Handle missing values
X_clean <- handle_missing_values(X, strategy = "mean")
cat(sprintf("Missing values handled. Shape: %d x %d\n", nrow(X_clean), ncol(X_clean)))

# Split data
data_split <- split_data(X_clean, y, test_size = 0.406, random_state = RANDOM_SEED)
X_train <- data_split$X_train
X_test <- data_split$X_test
y_train <- data_split$y_train
y_test <- data_split$y_test

# Standardize features
scaled_data <- standardize_features(X_train, X_test)
X_train_scaled <- scaled_data$X_train_scaled
X_test_scaled <- scaled_data$X_test_scaled

cat("Features standardized\n")

# ==================== STEP 3: TRAIN MODELS ====================
cat("\n[STEP 3] Training models...\n")

models <- train_all_models(X_train_scaled, y_train, random_state = RANDOM_SEED, verbose = TRUE)

# ==================== STEP 4: MAKE PREDICTIONS ====================
cat("\n[STEP 4] Making predictions on test set...\n")

predictions <- predict_all_models(models, X_test_scaled)
cat(sprintf("Predictions generated for %d models\n", length(predictions)))

# ==================== STEP 5: EVALUATE MODELS ====================
cat("\n[STEP 5] Evaluating models...\n")

results_df <- evaluate_all_models(predictions, y_test, verbose = TRUE)

# Save evaluation results
results_dir <- PORTFOLIO_R_DIR
dir.create(results_dir, showWarnings = FALSE, recursive = TRUE)
save_results(results_df, path = results_dir)

# ==================== STEP 6: VISUALIZATIONS ====================
cat("\n[STEP 6] Generating visualizations...\n")

# Model comparison plots
cat("Generating model comparison plots...\n")

p1 <- plot_model_comparison(results_df, metric = "R2")
ggsave(file.path(results_dir, "model_comparison_R2.png"), p1, width = 10, height = 6, dpi = 100)

p2 <- plot_model_comparison(results_df, metric = "MSE")
ggsave(file.path(results_dir, "model_comparison_MSE.png"), p2, width = 10, height = 6, dpi = 100)

p3 <- plot_model_comparison(results_df, metric = "MAE")
ggsave(file.path(results_dir, "model_comparison_MAE.png"), p3, width = 10, height = 6, dpi = 100)

# All metrics comparison
cat("Generating all metrics comparison...\n")
p4 <- plot_all_metrics(results_df)
ggsave(file.path(results_dir, "all_metrics_comparison.png"), p4, width = 14, height = 10, dpi = 100)

# Predictions vs actual
cat("Generating predictions vs actual plots...\n")
p5 <- plot_predictions_vs_actual(y_test, predictions)
ggsave(file.path(results_dir, "predictions_vs_actual.png"), p5, width = 14, height = 10, dpi = 100)

# Residuals
cat("Generating residuals plots...\n")
p6 <- plot_residuals(y_test, predictions)
ggsave(file.path(results_dir, "residuals_plot.png"), p6, width = 14, height = 10, dpi = 100)

# Feature importance
cat("Generating feature importance plots...\n")
importance_list <- list()

for (model_name in names(models)) {
  imp <- get_feature_importance(models[[model_name]], feature_names, top_n = 10)
  if (!is.null(imp)) {
    importance_list[[model_name]] <- imp
  }
}

if (length(importance_list) > 0) {
  p7 <- plot_feature_importance(importance_list)
  if (!is.null(p7)) {
    ggsave(file.path(results_dir, "feature_importance.png"), p7, width = 14, height = 10, dpi = 100)
  }
  
  # Print feature importance details
  cat("\n", strrep("=", 80), "\n")
  cat("FEATURE IMPORTANCE ANALYSIS\n")
  cat(strrep("=", 80), "\n")
  for (model_name in names(importance_list)) {
    cat(sprintf("\n%s:\n", model_name))
    print(importance_list[[model_name]])
  }
}

# ==================== SUMMARY ====================
cat("\n", strrep("=", 80), "\n")
cat("PROJECT SUMMARY\n")
cat(strrep("=", 80), "\n")

cat(sprintf("Dataset: Boston Housing Dataset\n"))
cat(sprintf("Total samples: %d\n", nrow(X)))
cat(sprintf("Number of features: %d\n", length(feature_names)))
cat(sprintf("Training samples: %d\n", nrow(X_train)))
cat(sprintf("Test samples: %d\n", nrow(X_test)))

cat(sprintf("\nModels trained: %d\n", length(models)))
for (model_name in names(models)) {
  cat(sprintf("  • %s\n", model_name))
}

best_idx <- which.max(results_df$R2)
best_model <- results_df$Model[best_idx]
best_r2 <- results_df$R2[best_idx]

cat(sprintf("\nBest performing model (by R²): %s\n", best_model))
cat(sprintf("Best R² score: %.6f\n", best_r2))

cat(sprintf("\nResults saved to: %s\n", results_dir))
cat(sprintf("Portfolio manifest saved to: %s\n", file.path(PORTFOLIO_SHARED_DIR, "portfolio_manifest.json")))
cat(strrep("=", 80), "\n\n")

manifest <- list(
  project = "Comparative-Modeling-of-Housing-Prices-Using-Machine-Learning",
  python_outputs = file.path(PORTFOLIO_ROOT, "python"),
  r_outputs = results_dir,
  shared_outputs = PORTFOLIO_SHARED_DIR
)
writeLines(jsonlite::toJSON(manifest, pretty = TRUE), file.path(PORTFOLIO_SHARED_DIR, "portfolio_manifest.json"))
cat("✓ Housing Price Prediction project completed successfully!\n\n")
