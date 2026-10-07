# Housing Price Prediction - Quick Start Guide

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Comparative-Modeling-of-Housing-Prices-Using-Machine-Learning
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Option 1: Run Main Script
```bash
python main.py
```

This will:
- Load the Boston Housing dataset
- Preprocess the data
- Train all models (Random Forest, Gradient Boosting, Regression Tree, Bagging)
- Evaluate model performance
- Generate visualizations and save results to `results/` folder

### Option 2: Use Jupyter Notebook
```bash
jupyter notebook notebooks/analysis.ipynb
```

Interactive notebook with step-by-step analysis and visualizations.

### Option 3: Use as a Python Module
```python
import sys
sys.path.insert(0, 'src')

from data_loader import load_boston_housing_dataset
from preprocessing import split_data, standardize_features
from models import HousingPriceModels
from evaluation import ModelEvaluator

# Load data
X, y, feature_names, _ = load_boston_housing_dataset()

# Preprocess
X_train, X_test, y_train, y_test = split_data(X, y)
X_train_scaled, X_test_scaled, _ = standardize_features(X_train, X_test)

# Train models
trainer = HousingPriceModels()
trainer.train_all(X_train_scaled, y_train)

# Evaluate
predictions = trainer.predict_all(X_test_scaled)
evaluator = ModelEvaluator()
results = evaluator.evaluate_all(predictions, y_test)
```

## Project Structure

```
├── README.md                           # Project description
├── QUICKSTART.md                       # This file
├── requirements.txt                    # Python dependencies
├── main.py                             # Main execution script
├── src/
│   ├── __init__.py                     # Package initialization
│   ├── config.py                       # Configuration settings
│   ├── data_loader.py                  # Data loading functions
│   ├── preprocessing.py                # Data preprocessing
│   ├── models.py                       # Model implementations
│   ├── evaluation.py                   # Evaluation and visualization
│   └── utils.py                        # Utility functions
├── notebooks/
│   └── analysis.ipynb                  # Interactive analysis notebook
├── data/                               # Data storage directory
├── models/                             # Saved models directory
└── results/                            # Results and visualizations directory
```

## Models Included

1. **Random Forest** (500 trees)
   - Ensemble method using bootstrap sampling
   - Out-of-bag score for performance estimation
   
2. **Gradient Boosting Machine** (10,000 trees)
   - Sequential ensemble method
   - Optimized for housing price prediction
   
3. **Regression Tree** (Decision Tree)
   - Single decision tree for regression
   - Baseline model for comparison
   
4. **Bagging Regressor** (100 estimators)
   - Bootstrap aggregating ensemble
   - Reduces variance through averaging

## Evaluation Metrics

- **MSE (Mean Squared Error)**: Average squared difference between predicted and actual values
- **RMSE (Root Mean Squared Error)**: Square root of MSE
- **MAE (Mean Absolute Error)**: Average absolute difference between predicted and actual values
- **R² (R-squared)**: Coefficient of determination (proportion of variance explained)
- **MAPE (Mean Absolute Percentage Error)**: Average percentage error

## Dataset Information

**Boston Housing Dataset:**
- **Samples**: 506
- **Features**: 13
- **Target**: MEDV (Median home value in $1000s)

**Key Features:**
- CRIM: Crime rate
- RM: Average rooms per dwelling
- AGE: Proportion of homes built before 1940
- LSTAT: Percentage of lower status population
- TAX: Property tax rate
- PTRATIO: Pupil-teacher ratio

## Results

After running the project, you'll get:
- **evaluation_results.csv**: Model performance metrics
- **model_comparison_*.png**: Comparison plots for each metric
- **all_metrics_comparison.png**: Comprehensive metrics visualization
- **predictions_vs_actual.png**: Prediction accuracy plots
- **residuals_plot.png**: Residual analysis plots
- **feature_importance.png**: Feature importance rankings

## Customization

Modify `src/config.py` to customize:
- Model hyperparameters
- Train/test split ratio
- Feature names
- Visualization settings
- Results directory path

## Performance Tips

1. Use the Jupyter notebook for interactive exploration
2. Modify model parameters in `config.py` for fine-tuning
3. Standardize features for better model performance
4. Monitor out-of-bag scores for Random Forest
5. Experiment with different train/test splits

## Troubleshooting

**Module import errors:**
```bash
pip install -r requirements.txt
python -m pip install --upgrade pip
```

**Memory issues with large datasets:**
- Reduce model complexity (fewer trees/depth)
- Use feature selection to reduce dimensionality
- Batch process predictions for very large datasets

**Visualization issues:**
- Ensure matplotlib backend is properly configured
- Use `%matplotlib inline` in Jupyter notebook

## References

- Boston Housing Dataset: [Kaggle](https://www.kaggle.com/datasets/altavish/boston-housing-dataset/)
- Scikit-learn Documentation: [sklearn.org](https://scikit-learn.org/)
- Model Comparison Paper: "Comparative Study of Machine Learning Algorithms"

## License

This project is open source and available under the MIT License.

## Author

Housing Price Prediction Project
