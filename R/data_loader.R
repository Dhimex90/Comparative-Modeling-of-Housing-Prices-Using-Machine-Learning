# Data loading and preprocessing for Boston Housing Dataset in R

#' Load Boston Housing Dataset
#'
#' @return A list containing X (features), y (target), feature_names, and target_name
load_boston_housing <- function() {
  # Load from MASS package
  library(MASS)
  
  data(Boston)
  
  # Separate features and target
  X <- Boston[, -which(names(Boston) == "medv")]
  y <- Boston$medv
  
  # Return as list
  return(list(
    X = X,
    y = y,
    feature_names = names(X),
    target_name = "MEDV"
  ))
}

#' Load Boston Housing Dataset from CSV
#'
#' @param file_path Path to CSV file
#'
#' @return A list containing X, y, feature_names, and target_name
load_from_csv <- function(file_path) {
  if (!file.exists(file_path)) {
    stop(paste("Dataset file not found:", file_path))
  }
  
  df <- read.csv(file_path)
  
  # Separate features and target
  target_col <- "MEDV"
  if (!(target_col %in% names(df))) {
    stop(paste("Target column", target_col, "not found in dataset"))
  }
  
  y <- df[[target_col]]
  X <- df[, -which(names(df) == target_col)]
  
  return(list(
    X = X,
    y = y,
    feature_names = names(X),
    target_name = target_col
  ))
}

#' Print dataset information
#'
#' @param X Features dataframe
#' @param y Target variable vector
print_dataset_info <- function(X, y) {
  cat("\n", strrep("=", 50), "\n")
  cat("DATASET INFORMATION\n")
  cat(strrep("=", 50), "\n")
  
  cat(sprintf("Number of samples: %d\n", nrow(X)))
  cat(sprintf("Number of features: %d\n", ncol(X)))
  
  cat("\nFeature names:\n")
  for (i in seq_along(names(X))) {
    cat(sprintf("  %2d. %s\n", i, names(X)[i]))
  }
  
  cat(sprintf("\nTarget variable: %s\n", "MEDV"))
  
  cat("\nTarget statistics:\n")
  cat(sprintf("  Mean: $%.2f (thousands)\n", mean(y)))
  cat(sprintf("  Min: $%.2f (thousands)\n", min(y)))
  cat(sprintf("  Max: $%.2f (thousands)\n", max(y)))
  cat(sprintf("  Std: $%.2f (thousands)\n", sd(y)))
  
  cat(sprintf("\nMissing values in features: %d\n", sum(is.na(X))))
  cat(sprintf("Missing values in target: %d\n", sum(is.na(y))))
  
  cat(strrep("=", 50), "\n\n")
}

#' Save dataset to CSV
#'
#' @param X Features dataframe
#' @param y Target variable vector
#' @param file_path Path to save CSV
save_dataset <- function(X, y, file_path) {
  df <- X
  df$MEDV <- y
  write.csv(df, file_path, row.names = FALSE)
  cat(sprintf("Dataset saved to %s\n", file_path))
}
