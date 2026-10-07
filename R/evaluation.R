# Model evaluation and visualization functions for R

#' Calculate evaluation metrics
#'
#' @param y_true True values
#' @param y_pred Predicted values
#' @param model_name Name of the model
#'
#' @return List of metrics
calculate_metrics <- function(y_true, y_pred, model_name) {
  residuals <- y_true - y_pred
  
  mse <- mean(residuals^2)
  rmse <- sqrt(mse)
  mae <- mean(abs(residuals))
  mape <- mean(abs(residuals / y_true)) * 100
  
  ss_res <- sum(residuals^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r_squared <- 1 - (ss_res / ss_tot)
  
  metrics <- data.frame(
    Model = model_name,
    MSE = mse,
    RMSE = rmse,
    MAE = mae,
    R2 = r_squared,
    MAPE = mape,
    stringsAsFactors = FALSE
  )
  
  return(metrics)
}

#' Evaluate all models
#'
#' @param predictions List of predictions
#' @param y_true True values
#' @param verbose Print results
#'
#' @return Dataframe with evaluation results
evaluate_all_models <- function(predictions, y_true, verbose = TRUE) {
  results_list <- list()
  
  for (model_name in names(predictions)) {
    results_list[[model_name]] <- calculate_metrics(
      y_true, 
      predictions[[model_name]], 
      model_name
    )
  }
  
  results_df <- do.call(rbind, results_list)
  rownames(results_df) <- NULL
  
  if (verbose) {
    print_results(results_df)
  }
  
  return(results_df)
}

#' Print evaluation results
#'
#' @param results_df Evaluation results dataframe
print_results <- function(results_df) {
  cat("\n", strrep("=", 80), "\n")
  cat("MODEL EVALUATION RESULTS\n")
  cat(strrep("=", 80), "\n")
  
  print(results_df, digits = 6)
  
  cat("\n", strrep("-", 80), "\n")
  cat("Best Models:\n")
  
  best_mse_idx <- which.min(results_df$MSE)
  cat(sprintf("  Lowest MSE: %s (%.6f)\n", 
              results_df$Model[best_mse_idx], 
              results_df$MSE[best_mse_idx]))
  
  best_r2_idx <- which.max(results_df$R2)
  cat(sprintf("  Highest R²: %s (%.6f)\n", 
              results_df$Model[best_r2_idx], 
              results_df$R2[best_r2_idx]))
  
  best_mae_idx <- which.min(results_df$MAE)
  cat(sprintf("  Lowest MAE: %s (%.6f)\n", 
              results_df$Model[best_mae_idx], 
              results_df$MAE[best_mae_idx]))
  
  cat(strrep("=", 80), "\n\n")
}

#' Save results to CSV
#'
#' @param results_df Results dataframe
#' @param filename Output filename
#' @param path Output path
save_results <- function(results_df, filename = "evaluation_results.csv", path = "results/") {
  dir.create(path, showWarnings = FALSE)
  filepath <- file.path(path, filename)
  write.csv(results_df, filepath, row.names = FALSE)
  cat(sprintf("Results saved to %s\n", filepath))
}

#' Plot model comparison
#'
#' @param results_df Results dataframe
#' @param metric Metric to plot
plot_model_comparison <- function(results_df, metric = "R2") {
  p <- ggplot(results_df, aes(x = Model, y = !!sym(metric), fill = Model)) +
    geom_col(color = "black", size = 1) +
    geom_text(aes(label = sprintf("%.4f", !!sym(metric))), 
              vjust = -0.5, size = 3.5) +
    labs(title = sprintf("Model Comparison - %s", metric),
         x = "Model",
         y = metric) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      axis.title = element_text(face = "bold", size = 12),
      axis.text.x = element_text(angle = 45, hjust = 1),
      panel.grid.major.y = element_line(color = "gray90"),
      legend.position = "none"
    )
  
  return(p)
}

#' Plot all metrics comparison
#'
#' @param results_df Results dataframe
plot_all_metrics <- function(results_df) {
  # Normalize metrics except R²
  results_norm <- results_df
  results_norm$MSE <- results_norm$MSE / max(results_norm$MSE)
  results_norm$RMSE <- results_norm$RMSE / max(results_norm$RMSE)
  results_norm$MAE <- results_norm$MAE / max(results_norm$MAE)
  
  # Reshape for plotting
  metrics_df <- data.frame()
  for (i in 1:nrow(results_df)) {
    for (metric in c("MSE", "RMSE", "MAE", "R2")) {
      if (metric == "R2") {
        value <- results_df[[metric]][i]
      } else {
        value <- results_norm[[metric]][i]
      }
      metrics_df <- rbind(metrics_df, data.frame(
        Model = results_df$Model[i],
        Metric = metric,
        Value = value
      ))
    }
  }
  
  p <- ggplot(metrics_df, aes(x = Model, y = Value, fill = Model)) +
    geom_col(color = "black", size = 0.8) +
    facet_wrap(~Metric, scales = "free_y", nrow = 2) +
    labs(title = "All Metrics Comparison",
         x = "Model",
         y = "Value") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      axis.title = element_text(face = "bold", size = 11),
      axis.text.x = element_text(angle = 45, hjust = 1),
      panel.grid.major.y = element_line(color = "gray90"),
      legend.position = "none",
      strip.text = element_text(face = "bold", size = 10)
    )
  
  return(p)
}

#' Plot predictions vs actual values
#'
#' @param y_true True values
#' @param predictions List of predictions
plot_predictions_vs_actual <- function(y_true, predictions) {
  plot_data <- data.frame()
  
  for (model_name in names(predictions)) {
    plot_data <- rbind(plot_data, data.frame(
      Model = model_name,
      Actual = y_true,
      Predicted = predictions[[model_name]]
    ))
  }
  
  p <- ggplot(plot_data, aes(x = Actual, y = Predicted)) +
    geom_point(alpha = 0.6, size = 2) +
    geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed", size = 1) +
    facet_wrap(~Model, nrow = 2) +
    labs(title = "Predictions vs Actual Values",
         x = "Actual Values ($1000s)",
         y = "Predicted Values ($1000s)") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      axis.title = element_text(face = "bold", size = 11),
      panel.grid.major = element_line(color = "gray90"),
      strip.text = element_text(face = "bold", size = 10)
    )
  
  return(p)
}

#' Plot residuals
#'
#' @param y_true True values
#' @param predictions List of predictions
plot_residuals <- function(y_true, predictions) {
  residuals_data <- data.frame()
  
  for (model_name in names(predictions)) {
    residuals_data <- rbind(residuals_data, data.frame(
      Model = model_name,
      Predicted = predictions[[model_name]],
      Residuals = y_true - predictions[[model_name]]
    ))
  }
  
  p <- ggplot(residuals_data, aes(x = Predicted, y = Residuals)) +
    geom_point(alpha = 0.6, size = 2) +
    geom_hline(yintercept = 0, color = "red", linetype = "dashed", size = 1) +
    facet_wrap(~Model, nrow = 2) +
    labs(title = "Residuals Plot",
         x = "Predicted Values ($1000s)",
         y = "Residuals ($1000s)") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      axis.title = element_text(face = "bold", size = 11),
      panel.grid.major = element_line(color = "gray90"),
      strip.text = element_text(face = "bold", size = 10)
    )
  
  return(p)
}

#' Plot feature importance
#'
#' @param importance_list List of feature importance dataframes
plot_feature_importance <- function(importance_list) {
  plot_data <- data.frame()
  
  for (model_name in names(importance_list)) {
    if (!is.null(importance_list[[model_name]])) {
      imp_df <- head(importance_list[[model_name]], 10)
      imp_df$Model <- model_name
      plot_data <- rbind(plot_data, imp_df)
    }
  }
  
  if (nrow(plot_data) == 0) {
    cat("No feature importance data available\n")
    return(NULL)
  }
  
  plot_data$Feature <- factor(plot_data$Feature, 
                              levels = unique(plot_data$Feature)[length(unique(plot_data$Feature)):1])
  
  p <- ggplot(plot_data, aes(x = Importance, y = Feature, fill = Model)) +
    geom_col(color = "black", size = 0.8) +
    facet_wrap(~Model, scales = "free_x", nrow = 2) +
    labs(title = "Feature Importance - Top 10 Features",
         x = "Importance",
         y = "Feature") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      axis.title = element_text(face = "bold", size = 11),
      panel.grid.major.x = element_line(color = "gray90"),
      legend.position = "none",
      strip.text = element_text(face = "bold", size = 10)
    )
  
  return(p)
}
