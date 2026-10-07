"""
Main execution script for housing price prediction project
"""

import sys
import os
import json
import numpy as np
import pandas as pd

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_boston_housing_dataset, get_dataset_info
from preprocessing import handle_missing_values, split_data, standardize_features
from models import HousingPriceModels
from evaluation import ModelEvaluator
from config import RANDOM_STATE, ensure_portfolio_dirs

def main():
    """
    Main execution function for the housing price prediction project
    """
    
    print("\n" + "="*80)
    print("COMPARATIVE MODELING OF HOUSING PRICES USING MACHINE LEARNING")
    print("="*80)
    
    # ==================== STEP 1: LOAD DATA ====================
    print("\n[STEP 1] Loading dataset...")
    X, y, feature_names, target_name = load_boston_housing_dataset()
    get_dataset_info(X, y)
    
    # ==================== STEP 2: DATA PREPROCESSING ====================
    print("[STEP 2] Preprocessing data...")
    
    # Handle missing values
    X_clean = handle_missing_values(X, strategy='mean')
    print(f"Missing values handled. Shape: {X_clean.shape}")
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = split_data(
        X_clean, y, test_size=0.406, random_state=RANDOM_STATE
    )
    
    # Standardize features
    X_train_scaled, X_test_scaled, scaler = standardize_features(X_train, X_test)
    print(f"Features standardized using StandardScaler")
    
    # ==================== STEP 3: TRAIN MODELS ====================
    print("\n[STEP 3] Training models...")
    
    # Initialize and train all models
    model_trainer = HousingPriceModels(random_state=RANDOM_STATE)
    trained_models = model_trainer.train_all(X_train_scaled, y_train, verbose=True)
    
    # ==================== STEP 4: MAKE PREDICTIONS ====================
    print("\n[STEP 4] Making predictions on test set...")
    
    predictions = model_trainer.predict_all(X_test_scaled)
    print(f"Predictions generated for {len(predictions)} models")
    
    # ==================== STEP 5: EVALUATE MODELS ====================
    print("\n[STEP 5] Evaluating models...")
    
    portfolio_paths = ensure_portfolio_dirs()
    evaluator = ModelEvaluator(results_path=str(portfolio_paths["python"]))
    results_df = evaluator.evaluate_all(predictions, y_test, verbose=True)
    
    # Save evaluation results
    evaluator.save_results(results_df)
    
    # ==================== STEP 6: VISUALIZATIONS ====================
    print("\n[STEP 6] Generating visualizations...")
    
    # Plot model comparison
    print("Generating model comparison plots...")
    evaluator.plot_model_comparison(results_df, metric='R²')
    evaluator.plot_model_comparison(results_df, metric='MSE')
    evaluator.plot_model_comparison(results_df, metric='MAE')
    
    # Plot all metrics
    print("Generating all metrics comparison...")
    evaluator.plot_all_metrics(results_df)
    
    # Plot predictions vs actual
    print("Generating predictions vs actual plots...")
    evaluator.plot_predictions_vs_actual(y_test.values, predictions)
    
    # Plot residuals
    print("Generating residuals plots...")
    evaluator.plot_residuals(y_test.values, predictions)
    
    # Get and plot feature importance
    print("Generating feature importance plots...")
    importance_dict = model_trainer.get_all_feature_importance(
        feature_names=feature_names,
        top_n=10
    )
    
    if importance_dict:
        evaluator.plot_feature_importance(importance_dict)
        
        # Print feature importance details
        print("\n" + "="*80)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*80)
        for model_name, importance_df in importance_dict.items():
            print(f"\n{model_name}:")
            print(importance_df.to_string(index=False))
    
    # ==================== SUMMARY ====================
    print("\n" + "="*80)
    print("PROJECT SUMMARY")
    print("="*80)
    print(f"Dataset: Boston Housing Dataset")
    print(f"Total samples: {len(X)}")
    print(f"Number of features: {len(feature_names)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"\nModels trained: {len(trained_models)}")
    for model_name in trained_models:
        print(f"  • {model_name}")
    print(f"\nBest performing model (by R²): {results_df.loc[results_df['R²'].idxmax(), 'Model']}")
    print(f"Best R² score: {results_df['R²'].max():.6f}")
    manifest_path = portfolio_paths["shared"] / "portfolio_manifest.json"
    manifest_data = {
        "project": "Comparative-Modeling-of-Housing-Prices-Using-Machine-Learning",
        "python_outputs": str(portfolio_paths["python"]),
        "r_outputs": str(portfolio_paths["r"]),
        "shared_outputs": str(portfolio_paths["shared"]),
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2))
    print(f"\nPortfolio outputs saved to: {portfolio_paths['root']}")
    print(f"Manifest saved to: {manifest_path}")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
