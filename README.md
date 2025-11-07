# Comparative-Modeling-of-Housing-Prices-Using-Machine-Learning
This project compares various machine learning models to predict housing prices using the Boston Housing dataset. We explore and implement several models such as Random Forest, Gradient Boosting Machine (GBM), Regression Trees, and Bagging to evaluate their predictive performance.
# Housing Price Prediction using Machine Learning

This project compares various machine learning models to predict housing prices using the Boston Housing dataset. We explore and implement several models such as Random Forest, Gradient Boosting Machine (GBM), Regression Trees, and Bagging to evaluate their predictive performance.

## Project Overview

Housing prices are influenced by complex socio-economic and structural factors. This project utilizes machine learning models to better predict housing prices using data from Boston neighborhoods. 

**Objective**:  
To evaluate the performance of different machine learning models and identify key features influencing housing prices in Boston.

**Key Models Used**:  
- Random Forest
- Gradient Boosting Machine (GBM)
- Regression Trees
- Bagging

---

## Dataset

The dataset used in this study is the **Boston Housing Dataset**, which includes 506 observations and 14 variables. The primary target variable is `MEDV` (median value of homes). Some features include:
- **CRIM**: Crime rate
- **RM**: Average number of rooms per dwelling
- **AGE**: Proportion of older homes
- **LSTAT**: Percentage of lower status population
- **TAX**: Property tax rate

Dataset Source: [Kaggle Boston Housing Dataset](https://www.kaggle.com/datasets/altavish/boston-housing-dataset/data)

---

## Methodology

### Preprocessing:
- Imputed missing values with column means.
- Split the data into training and testing sets (300 training, 206 testing).
  
### Models:
- **Random Forest**: 500 trees, evaluated with out-of-bag error.
- **GBM**: Gradient boosting with 10,000 trees, tuned using learning rate and depth.
- **Regression Tree**: Basic decision tree for regression.
- **Bagging**: Ensemble model with bootstrap sampling.

### Performance Metrics:
- **MSE (Mean Squared Error)**
- **R² (R-squared)**

---

## Project Workflow

1. **Data Preprocessing**: Clean the dataset and handle missing values.
2. **Model Training**: Train Random Forest, GBM, Regression Tree, and Bagging models.
3. **Model Evaluation**: Evaluate models on test data using MSE and R².
4. **Visualization**: Generate feature importance plots and residual plots.

---

## Installation & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/housing-price-prediction.git
   cd housing-price-prediction
