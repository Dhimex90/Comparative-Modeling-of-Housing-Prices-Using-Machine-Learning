"""
Data preprocessing module
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def handle_missing_values(X, strategy='mean'):
    """
    Handle missing values in the dataset.
    
    Args:
        X (pd.DataFrame): Input features
        strategy (str): Strategy to handle missing values ('mean', 'median', 'drop')
        
    Returns:
        pd.DataFrame: Features with missing values handled
    """
    X_copy = X.copy()
    
    if strategy == 'mean':
        missing_cols = X_copy.columns[X_copy.isnull().any()]
        for col in missing_cols:
            X_copy[col].fillna(X_copy[col].mean(), inplace=True)
    elif strategy == 'median':
        missing_cols = X_copy.columns[X_copy.isnull().any()]
        for col in missing_cols:
            X_copy[col].fillna(X_copy[col].median(), inplace=True)
    elif strategy == 'drop':
        X_copy = X_copy.dropna()
    
    return X_copy

def standardize_features(X_train, X_test=None, fit_scaler=True):
    """
    Standardize features using StandardScaler.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Test features (optional)
        fit_scaler (bool): Whether to fit the scaler
        
    Returns:
        tuple: Scaled training data and test data (if provided), scaler object
    """
    scaler = StandardScaler()
    
    if fit_scaler:
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        return X_train_scaled, X_test_scaled, scaler
    
    return X_train_scaled, scaler

def split_data(X, y, test_size=0.406, random_state=42):
    """
    Split data into training and test sets.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        test_size (float): Proportion of data to use as test set
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"\nData Split:")
    print(f"  Training set size: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Test set size: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test

def remove_outliers(X, y, method='iqr', threshold=1.5):
    """
    Remove outliers from dataset.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        method (str): Method to detect outliers ('iqr' or 'zscore')
        threshold (float): Threshold for outlier detection
        
    Returns:
        tuple: X_cleaned, y_cleaned
    """
    if method == 'iqr':
        Q1 = y.quantile(0.25)
        Q3 = y.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        mask = (y >= lower_bound) & (y <= upper_bound)
    elif method == 'zscore':
        from scipy import stats
        z_scores = np.abs(stats.zscore(y))
        mask = z_scores < threshold
    
    return X[mask], y[mask]
