#!/usr/bin/env python
"""
Quick demo script to showcase the housing price prediction models
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from data_loader import load_boston_housing_dataset
from preprocessing import split_data, standardize_features
from models import HousingPriceModels
from evaluation import ModelEvaluator
from config import ensure_portfolio_dirs

def demo():
    """Run a quick demo of the models"""
    
    print("\n" + "="*60)
    print("QUICK DEMO: Housing Price Prediction Models")
    print("="*60)
    
    # Load data
    print("\n1. Loading dataset...")
    X, y, feature_names, _ = load_boston_housing_dataset()
    print(f"   ✓ Loaded {len(X)} samples with {len(feature_names)} features")
    
    # Preprocess
    print("\n2. Preprocessing data...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.406)
    X_train_scaled, X_test_scaled, _ = standardize_features(X_train, X_test)
    print(f"   ✓ Train: {len(X_train_scaled)}, Test: {len(X_test_scaled)}")
    
    # Train
    print("\n3. Training models...")
    trainer = HousingPriceModels()
    trainer.train_all(X_train_scaled, y_train, verbose=False)
    print(f"   ✓ Trained {len(trainer.get_model_names())} models")
    
    # Predict
    print("\n4. Making predictions...")
    predictions = trainer.predict_all(X_test_scaled)
    print(f"   ✓ Generated predictions for {len(predictions)} models")
    
    # Evaluate
    print("\n5. Evaluating models...")
    portfolio_paths = ensure_portfolio_dirs()
    evaluator = ModelEvaluator(results_path=str(portfolio_paths["python"]))
    results = evaluator.evaluate_all(predictions, y_test, verbose=False)
    
    # Display results
    print("\n" + "-"*60)
    print("RESULTS:")
    print("-"*60)
    for _, row in results.iterrows():
        print(f"{row['Model']:20s} | R²: {row['R²']:.4f} | MSE: {row['MSE']:.4f} | MAE: {row['MAE']:.4f}")
    
    best_idx = results['R²'].idxmax()
    best_model = results.loc[best_idx, 'Model']
    best_r2 = results.loc[best_idx, 'R²']
    
    print("-"*60)
    print(f"\n🏆 Best Model: {best_model} (R² = {best_r2:.4f})")
    print(f"\nPortfolio outputs saved in: {portfolio_paths['root']}")
    print("\n" + "="*60 + "\n")
    
    return results

if __name__ == "__main__":
    demo()
