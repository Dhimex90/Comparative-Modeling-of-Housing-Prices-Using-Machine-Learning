"""
Data loading and preprocessing module for Boston Housing Dataset
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

def load_boston_housing_dataset():
    """
    Load Boston Housing dataset from the repository CSV file when available.
    Falls back to sklearn only for compatibility if the CSV is missing.
    
    Returns:
        tuple: (X, y, feature_names, target_name)
    """
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "boston_housing.csv"

    if data_path.exists():
        df = pd.read_csv(data_path)
        target_col = 'MEDV'
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")
        y = df[target_col]
        X = df.drop(columns=[target_col])
        return X, y, X.columns.tolist(), target_col

    try:
        from sklearn.datasets import load_boston
    except ImportError as exc:  # pragma: no cover - compatibility fallback
        raise ImportError("Boston housing dataset CSV not found and sklearn's load_boston is unavailable") from exc

    boston = load_boston()
    X = pd.DataFrame(boston.data, columns=boston.feature_names)
    y = pd.Series(boston.target, name='MEDV')
    X.columns = X.columns.str.strip()
    return X, y, X.columns.tolist(), y.name

def load_from_csv(file_path):
    """
    Load Boston Housing dataset from CSV file.
    
    Args:
        file_path (str): Path to CSV file
        
    Returns:
        tuple: (X, y, feature_names, target_name)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    # Separate features and target
    target_col = 'MEDV'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    return X, y, X.columns.tolist(), target_col

def save_dataset(X, y, file_path):
    """
    Save dataset to CSV file.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
        file_path (str): Path to save CSV file
    """
    df = X.copy()
    df['MEDV'] = y
    df.to_csv(file_path, index=False)
    print(f"Dataset saved to {file_path}")

def get_dataset_info(X, y):
    """
    Print dataset information.
    
    Args:
        X (pd.DataFrame): Features
        y (pd.Series): Target variable
    """
    print("\n" + "="*50)
    print("DATASET INFORMATION")
    print("="*50)
    print(f"Number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"\nFeature names:")
    for i, col in enumerate(X.columns, 1):
        print(f"  {i:2d}. {col}")
    print(f"\nTarget variable: {y.name}")
    print(f"\nTarget statistics:")
    print(f"  Mean: ${y.mean():.2f} (thousands)")
    print(f"  Min: ${y.min():.2f} (thousands)")
    print(f"  Max: ${y.max():.2f} (thousands)")
    print(f"  Std: ${y.std():.2f} (thousands)")
    print(f"\nMissing values in features: {X.isnull().sum().sum()}")
    print(f"Missing values in target: {y.isnull().sum()}")
    print("="*50 + "\n")
