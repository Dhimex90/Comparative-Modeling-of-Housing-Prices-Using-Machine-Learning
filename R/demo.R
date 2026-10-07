# Quick demo script for R housing price prediction

script_path <- NULL
args <- commandArgs(trailingOnly = FALSE)
for (arg in args) {
  if (startsWith(arg, "--file=")) {
    script_path <- sub("^--file=", "", arg)
    break
  }
}
if (is.null(script_path)) {
  script_path <- "demo.R"
}
script_dir <- dirname(normalizePath(script_path))

required_packages <- c("MASS", "randomForest", "gbm", "rpart")

missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages) > 0) {
  stop(sprintf("Missing required packages: %s", paste(missing_packages, collapse = ", ")))
}

for (pkg in required_packages) {
  suppressPackageStartupMessages(library(pkg, character.only = TRUE))
}

# Source configuration and modules
source(file.path(script_dir, "config.R"))
source(file.path(script_dir, "data_loader.R"))
source(file.path(script_dir, "preprocessing.R"))
source(file.path(script_dir, "models.R"))
source(file.path(script_dir, "evaluation.R"))

cat("\n", strrep("=", 60), "\n")
cat("QUICK DEMO: Housing Price Prediction Models\n")
cat(strrep("=", 60), "\n")

# 1. Load data
cat("\n1. Loading dataset...\n")
dataset <- load_boston_housing()
X <- dataset$X
y <- dataset$y
feature_names <- dataset$feature_names
cat(sprintf("   ✓ Loaded %d samples with %d features\n", nrow(X), ncol(X)))

# 2. Preprocess
cat("\n2. Preprocessing data...\n")
X_clean <- handle_missing_values(X)
data_split <- split_data(X_clean, y, test_size = 0.406)
scaled_data <- standardize_features(data_split$X_train, data_split$X_test)
cat(sprintf("   ✓ Train: %d, Test: %d\n", nrow(scaled_data$X_train_scaled), nrow(scaled_data$X_test_scaled)))

# 3. Train
cat("\n3. Training models...\n")
models <- train_all_models(scaled_data$X_train_scaled, data_split$y_train, verbose = FALSE)
cat(sprintf("   ✓ Trained %d models\n", length(models)))

# 4. Predict
cat("\n4. Making predictions...\n")
predictions <- predict_all_models(models, scaled_data$X_test_scaled)
cat(sprintf("   ✓ Generated predictions for %d models\n", length(predictions)))

# 5. Evaluate
cat("\n5. Evaluating models...\n")
results_df <- evaluate_all_models(predictions, data_split$y_test, verbose = FALSE)

# Display results
cat("\n", strrep("-", 60), "\n")
cat("RESULTS:\n")
cat(strrep("-", 60), "\n")

for (i in 1:nrow(results_df)) {
  cat(sprintf("%20s | R²: %.4f | MSE: %.4f | MAE: %.4f\n",
              results_df$Model[i],
              results_df$R2[i],
              results_df$MSE[i],
              results_df$MAE[i]))
}

cat(strrep("-", 60), "\n")

best_idx <- which.max(results_df$R2)
cat(sprintf("\n🏆 Best Model: %s (R² = %.4f)\n", results_df$Model[best_idx], results_df$R2[best_idx]))

cat("\n", strrep("=", 60), "\n\n")
