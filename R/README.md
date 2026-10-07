# R Implementation - Housing Price Prediction

This directory contains the R implementation of the Comparative Modeling of Housing Prices using Machine Learning project.

## Quick Start

### 1. Install Required Packages

Run the setup script to install all dependencies:

```r
source("setup.R")
```

Or manually install packages:

```r
install.packages(c("tidyverse", "caret", "randomForest", "gbm", "rpart", 
                   "rpart.plot", "ggplot2", "gridExtra", "MLmetrics", 
                   "scales", "MASS"))
```

### 2. Run Quick Demo

```bash
# From R console
Rscript demo.R

# Or from command line
R --no-save < demo.R
```

### 3. Run Full Analysis

```bash
# From R console
Rscript main.R

# Or from command line
R --no-save < main.R
```

### 4. Interactive Analysis (R Markdown)

Open and knit the R Markdown document:

```r
# In RStudio or R console
rmarkdown::render("analysis.Rmd")
```

## Project Structure

```
R/
├── setup.R                 # Package installation and loading
├── config.R                # Configuration settings
├── data_loader.R           # Data loading functions
├── preprocessing.R         # Data preprocessing functions
├── models.R                # Model training functions
├── evaluation.R            # Evaluation and visualization functions
├── main.R                  # Main execution script
├── demo.R                  # Quick demo script
├── analysis.Rmd            # Interactive R Markdown analysis
└── README.md               # This file
```

## Files Overview

### setup.R
- Installs all required R packages
- Loads packages into workspace

### config.R
- Configuration parameters
- Feature names and paths
- Model hyperparameters
- Random seed for reproducibility

### data_loader.R
- `load_boston_housing()`: Load dataset from MASS package
- `load_from_csv()`: Load from CSV file
- `print_dataset_info()`: Display dataset statistics
- `save_dataset()`: Save dataset to CSV

### preprocessing.R
- `handle_missing_values()`: Impute missing values
- `standardize_features()`: Normalize features
- `split_data()`: Train/test split
- `remove_outliers()`: Outlier detection and removal

### models.R
- `train_random_forest()`: Train Random Forest (500 trees)
- `train_gbm()`: Train Gradient Boosting (10,000 trees)
- `train_regression_tree()`: Train Decision Tree
- `train_bagging()`: Train Bagging model
- `predict_model()`: Make predictions
- `get_feature_importance()`: Extract feature importance
- `train_all_models()`: Train all models in sequence
- `predict_all_models()`: Predict with all models

### evaluation.R
- `calculate_metrics()`: Calculate MSE, RMSE, MAE, R², MAPE
- `evaluate_all_models()`: Evaluate all models
- `print_results()`: Display results table
- `save_results()`: Save results to CSV
- `plot_model_comparison()`: Compare models on a metric
- `plot_all_metrics()`: Compare all metrics
- `plot_predictions_vs_actual()`: Scatter plots of predictions
- `plot_residuals()`: Residual plots
- `plot_feature_importance()`: Feature importance plots

### main.R
Main execution script that:
1. Loads and explores data
2. Preprocesses data
3. Trains all models
4. Makes predictions
5. Evaluates models
6. Generates visualizations
7. Saves results

### demo.R
Quick demo that runs a complete analysis in minimal output format.

### analysis.Rmd
Interactive R Markdown document with:
- Step-by-step explanations
- Code chunks that can be run independently
- Inline visualizations
- HTML output report

## Models Implemented

1. **Random Forest** (500 trees)
   - Package: randomForest
   - Ensemble method using bootstrap sampling
   - OOB error for cross-validation

2. **Gradient Boosting Machine** (10,000 trees)
   - Package: gbm
   - Sequential ensemble method
   - Learning rate: 0.1, Depth: 5

3. **Regression Tree**
   - Package: rpart
   - Single decision tree for regression
   - ANOVA splitting criterion

4. **Bagging Regressor** (100 estimators)
   - Package: randomForest (mtry = all features)
   - Bootstrap aggregating
   - Variance reduction through averaging

## Evaluation Metrics

- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

## Dataset

**Boston Housing Dataset:**
- 506 observations
- 13 features
- Target: MEDV (Median home value in $1000s)

**Features:**
- CRIM: Crime rate by town
- ZN: Proportion of residential land
- INDUS: Proportion of non-retail business
- CHAS: Charles River dummy variable
- NOX: Nitric oxide concentration
- RM: Average rooms per dwelling
- AGE: Proportion of homes built before 1940
- DIS: Distance to employment centers
- RAD: Accessibility to radial highways
- TAX: Full-value property tax rate
- PTRATIO: Pupil-teacher ratio
- B: 1000(Bk - 0.63)^2
- LSTAT: Percentage lower status population

## Output

### Console Output
- Dataset information
- Model training progress
- Evaluation metrics table
- Feature importance rankings
- Summary statistics

### Saved Files (results/)
- `evaluation_results.csv`: Model metrics
- `model_comparison_R2.png`: R² comparison
- `model_comparison_MSE.png`: MSE comparison
- `model_comparison_MAE.png`: MAE comparison
- `all_metrics_comparison.png`: All metrics
- `predictions_vs_actual.png`: Prediction accuracy
- `residuals_plot.png`: Residual analysis
- `feature_importance.png`: Feature rankings

## Tips and Tricks

### Using Individual Functions

```r
# Source configuration
source("config.R")
source("data_loader.R")
source("preprocessing.R")
source("models.R")
source("evaluation.R")

# Load data
dataset <- load_boston_housing()
X <- dataset$X
y <- dataset$y

# Split and scale
data_split <- split_data(X, y, test_size = 0.406)
scaled <- standardize_features(data_split$X_train, data_split$X_test)

# Train a single model
rf_model <- train_random_forest(scaled$X_train_scaled, data_split$y_train)

# Get predictions
preds <- predict_model(rf_model, scaled$X_test_scaled)

# Evaluate
metrics <- calculate_metrics(data_split$y_test, preds, "Random Forest")
print(metrics)
```

### Customizing Models

Edit `config.R` to modify model hyperparameters:

```r
MODEL_PARAMS <- list(
  random_forest = list(ntree = 1000),  # Increase trees
  gbm = list(n.trees = 5000),           # Reduce trees
  regression_tree = list(cp = 0.01),    # Complexity parameter
  bagging = list(ntree = 50)             # Reduce bagging trees
)
```

### Using ggplot2 Customization

All visualization functions return ggplot2 objects that can be further customized:

```r
p <- plot_model_comparison(results_df, "R2")
p + theme_dark() + labs(title = "My Custom Title")
```

## Troubleshooting

### Package Installation Issues
```r
# Update packages
update.packages()

# Install with dependencies
install.packages("gbm", dependencies = TRUE)
```

### Memory Issues
- Reduce number of GBM trees in config.R
- Use feature selection before training
- Process in batches

### Path Issues
- Ensure you're in the R directory: `setwd("path/to/R")`
- Use absolute paths for data/results directories

## References

- Boston Housing Dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/housing)
- randomForest: [CRAN](https://cran.r-project.org/web/packages/randomForest/)
- gbm: [CRAN](https://cran.r-project.org/web/packages/gbm/)
- ggplot2: [ggplot2.tidyverse.org](https://ggplot2.tidyverse.org/)
- tidyverse: [tidyverse.org](https://www.tidyverse.org/)

## License

This R implementation is part of the Comparative-Modeling-of-Housing-Prices project and is available under the MIT License.
