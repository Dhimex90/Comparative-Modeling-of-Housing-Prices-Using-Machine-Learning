# R packages required for the housing price prediction project
# Install all packages using: install.packages(c(...))

packages <- c(
  "tidyverse",      # Data manipulation and visualization
  "caret",          # Machine learning framework
  "randomForest",   # Random Forest implementation
  "gbm",            # Gradient Boosting Machine
  "rpart",          # Regression trees
  "rpart.plot",     # Tree visualization
  "ggplot2",        # Advanced plotting
  "gridExtra",      # Arrange multiple plots
  "MLmetrics",      # ML evaluation metrics
  "scales",         # Scaling utilities
  "MASS"            # Boston Housing dataset (alternative)
)

# Install missing packages
new_packages <- packages[!(packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) {
  cat("Installing missing packages:", paste(new_packages, collapse=", "), "\n")
  install.packages(new_packages, dependencies = TRUE)
}

# Load all packages
invisible(lapply(packages, library, character.only = TRUE))

cat("All R packages loaded successfully!\n")
