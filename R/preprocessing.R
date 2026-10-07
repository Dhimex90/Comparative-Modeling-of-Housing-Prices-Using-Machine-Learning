# Data preprocessing functions for R

#' Handle missing values
#'
#' @param X Features dataframe
#' @param strategy Strategy to handle missing values: 'mean', 'median', 'drop'
#'
#' @return Cleaned dataframe
handle_missing_values <- function(X, strategy = "mean") {
  X_clean <- X
  
  if (strategy == "mean") {
    for (col in names(X_clean)) {
      if (any(is.na(X_clean[[col]]))) {
        X_clean[[col]][is.na(X_clean[[col]])] <- mean(X_clean[[col]], na.rm = TRUE)
      }
    }
  } else if (strategy == "median") {
    for (col in names(X_clean)) {
      if (any(is.na(X_clean[[col]]))) {
        X_clean[[col]][is.na(X_clean[[col]])] <- median(X_clean[[col]], na.rm = TRUE)
      }
    }
  } else if (strategy == "drop") {
    X_clean <- na.omit(X_clean)
  }
  
  return(X_clean)
}

#' Standardize features
#'
#' @param X_train Training features
#' @param X_test Test features (optional)
#'
#' @return List with scaled training data, test data (if provided), and scale parameters
standardize_features <- function(X_train, X_test = NULL) {
  # Calculate mean and sd from training data
  centers <- sapply(X_train, mean)
  scales <- sapply(X_train, sd)
  
  # Scale training data
  X_train_scaled <- sweep(sweep(X_train, 2, centers), 2, scales, "/")
  
  # Scale test data if provided
  X_test_scaled <- NULL
  if (!is.null(X_test)) {
    X_test_scaled <- sweep(sweep(X_test, 2, centers), 2, scales, "/")
  }
  
  return(list(
    X_train_scaled = X_train_scaled,
    X_test_scaled = X_test_scaled,
    centers = centers,
    scales = scales
  ))
}

#' Split data into training and test sets
#'
#' @param X Features dataframe
#' @param y Target variable
#' @param test_size Proportion for test set
#' @param random_state Random seed
#'
#' @return List with X_train, X_test, y_train, y_test
split_data <- function(X, y, test_size = 0.406, random_state = 42) {
  set.seed(random_state)
  
  n <- nrow(X)
  test_indices <- sample(1:n, size = round(n * test_size))
  train_indices <- setdiff(1:n, test_indices)
  
  X_train <- X[train_indices, ]
  X_test <- X[test_indices, ]
  y_train <- y[train_indices]
  y_test <- y[test_indices]
  
  cat(sprintf("\nData Split:\n"))
  cat(sprintf("  Training set size: %d (%.1f%%)\n", length(y_train), length(y_train)/n*100))
  cat(sprintf("  Test set size: %d (%.1f%%)\n", length(y_test), length(y_test)/n*100))
  
  return(list(
    X_train = X_train,
    X_test = X_test,
    y_train = y_train,
    y_test = y_test
  ))
}

#' Remove outliers from dataset
#'
#' @param X Features dataframe
#' @param y Target variable
#' @param method Method to detect outliers: 'iqr' or 'zscore'
#' @param threshold Threshold for outlier detection
#'
#' @return List with cleaned X and y
remove_outliers <- function(X, y, method = "iqr", threshold = 1.5) {
  if (method == "iqr") {
    Q1 <- quantile(y, 0.25)
    Q3 <- quantile(y, 0.75)
    IQR <- Q3 - Q1
    lower_bound <- Q1 - threshold * IQR
    upper_bound <- Q3 + threshold * IQR
    mask <- (y >= lower_bound) & (y <= upper_bound)
  } else if (method == "zscore") {
    z_scores <- abs((y - mean(y)) / sd(y))
    mask <- z_scores < threshold
  }
  
  return(list(
    X = X[mask, ],
    y = y[mask]
  ))
}
