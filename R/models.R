# Machine learning models for housing price prediction in R

#' Initialize and train Random Forest model
#'
#' @param X_train Training features
#' @param y_train Training target
#' @param ntree Number of trees
#'
#' @return Trained Random Forest model
train_random_forest <- function(X_train, y_train, ntree = 500) {
  cat("Training Random Forest...\n")
  
  model <- randomForest(
    x = X_train,
    y = y_train,
    ntree = ntree,
    importance = TRUE,
    localImp = TRUE
  )
  
  cat(sprintf("  OOB Error: %.4f\n", tail(model$mse, 1)))
  return(model)
}

#' Initialize and train Gradient Boosting Machine
#'
#' @param X_train Training features
#' @param y_train Training target
#' @param n_trees Number of trees
#' @param depth Interaction depth
#' @param shrinkage Learning rate
#'
#' @return Trained GBM model
train_gbm <- function(X_train, y_train, n_trees = 10000, depth = 5, shrinkage = 0.1) {
  cat("Training Gradient Boosting Machine...\n")
  
  # Combine features and target for GBM
  train_data <- data.frame(X_train, y = y_train)
  
  model <- gbm(
    y ~ .,
    data = train_data,
    distribution = "gaussian",
    n.trees = n_trees,
    interaction.depth = depth,
    shrinkage = shrinkage,
    verbose = FALSE
  )
  
  cat(sprintf("  Model trained with %d trees\n", n_trees))
  return(model)
}

#' Initialize and train Regression Tree
#'
#' @param X_train Training features
#' @param y_train Training target
#'
#' @return Trained regression tree
train_regression_tree <- function(X_train, y_train) {
  cat("Training Regression Tree...\n")
  
  model <- rpart(
    y ~ .,
    data = data.frame(X_train, y = y_train),
    method = "anova"
  )
  
  cat(sprintf("  Tree with %d nodes\n", length(unique(model$where))))
  return(model)
}

#' Initialize and train Bagging model
#'
#' @param X_train Training features
#' @param y_train Training target
#' @param ntree Number of trees
#'
#' @return Trained Bagging model
train_bagging <- function(X_train, y_train, ntree = 100) {
  cat("Training Bagging Regressor...\n")
  
  model <- randomForest(
    x = X_train,
    y = y_train,
    mtry = ncol(X_train),  # Use all features for bagging
    ntree = ntree,
    importance = TRUE
  )
  
  cat(sprintf("  Model trained with %d trees\n", ntree))
  return(model)
}

#' Make predictions with a trained model
#'
#' @param model Trained model
#' @param X_test Test features
#' @param model_name Name of the model
#'
#' @return Predictions
predict_model <- function(model, X_test, model_name = NULL) {
  if (grepl("gbm", class(model), ignore.case = TRUE)) {
    # GBM requires number of trees
    predictions <- predict(model, X_test, n.trees = model$n.trees)
  } else if (grepl("rpart", class(model), ignore.case = TRUE)) {
    # RPART prediction
    predictions <- predict(model, X_test)
  } else {
    # Random Forest and Bagging
    predictions <- predict(model, X_test)
  }
  
  return(as.numeric(predictions))
}

#' Get feature importance from a model
#'
#' @param model Trained model
#' @param feature_names Names of features
#' @param top_n Number of top features to return
#'
#' @return Dataframe with feature importance
get_feature_importance <- function(model, feature_names = NULL, top_n = NULL) {
  importance_values <- NULL
  
  if (inherits(model, "randomForest")) {
    # Random Forest importance
    importance_values <- model$importance[, "IncNodePurity"]
  } else if (inherits(model, "gbm")) {
    # GBM importance
    summary_df <- summary(model, plotit = FALSE)
    importance_values <- summary_df$rel.inf
    if (is.null(feature_names)) {
      feature_names <- summary_df$var
    }
  } else if (inherits(model, "rpart")) {
    # RPART doesn't have built-in importance, use variable usage
    cat("Feature importance not available for Regression Trees\n")
    return(NULL)
  }
  
  if (is.null(feature_names)) {
    if (inherits(model, "randomForest")) {
      feature_names <- rownames(model$importance)
    } else {
      feature_names <- names(model$coef)[-1]
    }
  }
  
  importance_df <- data.frame(
    Feature = feature_names,
    Importance = as.numeric(importance_values)
  )
  
  importance_df <- importance_df[order(-importance_df$Importance), ]
  
  if (!is.null(top_n)) {
    importance_df <- head(importance_df, top_n)
  }
  
  return(importance_df)
}

#' Train all models
#'
#' @param X_train Training features
#' @param y_train Training target
#' @param random_state Random seed
#' @param verbose Print training progress
#'
#' @return List of trained models
train_all_models <- function(X_train, y_train, random_state = 42, verbose = TRUE) {
  set.seed(random_state)
  
  if (verbose) {
    cat("\n", strrep("=", 60), "\n")
    cat("TRAINING MODELS\n")
    cat(strrep("=", 60), "\n\n")
  }
  
  models <- list(
    `Random Forest` = train_random_forest(X_train, y_train),
    `Gradient Boosting` = train_gbm(X_train, y_train),
    `Regression Tree` = train_regression_tree(X_train, y_train),
    `Bagging` = train_bagging(X_train, y_train)
  )
  
  if (verbose) {
    cat("\n", strrep("=", 60), "\n\n")
  }
  
  return(models)
}

#' Predict with all models
#'
#' @param models List of trained models
#' @param X_test Test features
#'
#' @return List of predictions for each model
predict_all_models <- function(models, X_test) {
  predictions <- list()
  
  for (model_name in names(models)) {
    predictions[[model_name]] <- predict_model(models[[model_name]], X_test)
  }
  
  return(predictions)
}
