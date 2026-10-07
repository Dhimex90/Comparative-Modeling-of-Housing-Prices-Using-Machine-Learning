"""
Machine Learning models for housing price prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    BaggingRegressor
)
from sklearn.tree import DecisionTreeRegressor
import warnings

warnings.filterwarnings('ignore')

class HousingPriceModels:
    """
    Container class for all housing price prediction models
    """
    
    def __init__(self, random_state=42):
        """
        Initialize all models.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.trained_models = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all model instances"""
        # Random Forest Model
        self.models['Random Forest'] = RandomForestRegressor(
            n_estimators=500,
            random_state=self.random_state,
            oob_score=True,
            n_jobs=-1,
            verbose=0
        )
        
        # Gradient Boosting Machine
        self.models['Gradient Boosting'] = GradientBoostingRegressor(
            n_estimators=10000,
            learning_rate=0.1,
            max_depth=5,
            random_state=self.random_state,
            verbose=0
        )
        
        # Regression Tree (Decision Tree)
        self.models['Regression Tree'] = DecisionTreeRegressor(
            random_state=self.random_state
        )
        
        # Bagging Regressor
        self.models['Bagging'] = BaggingRegressor(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1
        )
    
    def train_all(self, X_train, y_train, verbose=True):
        """
        Train all models on training data.
        
        Args:
            X_train (pd.DataFrame or np.ndarray): Training features
            y_train (pd.Series or np.ndarray): Training target
            verbose (bool): Print training progress
            
        Returns:
            dict: Dictionary of trained models
        """
        if verbose:
            print("\n" + "="*60)
            print("TRAINING MODELS")
            print("="*60)
        
        for model_name, model in self.models.items():
            if verbose:
                print(f"\nTraining {model_name}...")
            
            model.fit(X_train, y_train)
            self.trained_models[model_name] = model
            
            # Print OOB score for Random Forest if available
            if hasattr(model, 'oob_score_'):
                if verbose:
                    print(f"  OOB Score: {model.oob_score_:.4f}")
        
        if verbose:
            print("\n" + "="*60)
        
        return self.trained_models
    
    def predict(self, model_name, X_test):
        """
        Make predictions using a specific trained model.
        
        Args:
            model_name (str): Name of the model
            X_test (pd.DataFrame or np.ndarray): Test features
            
        Returns:
            np.ndarray: Predictions
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained. Train models first.")
        
        return self.trained_models[model_name].predict(X_test)
    
    def predict_all(self, X_test):
        """
        Make predictions using all trained models.
        
        Args:
            X_test (pd.DataFrame or np.ndarray): Test features
            
        Returns:
            dict: Dictionary of predictions for each model
        """
        predictions = {}
        for model_name in self.trained_models:
            predictions[model_name] = self.predict(model_name, X_test)
        
        return predictions
    
    def get_feature_importance(self, model_name, feature_names=None, top_n=None):
        """
        Get feature importance scores for models that support it.
        
        Args:
            model_name (str): Name of the model
            feature_names (list): Names of features for better display
            top_n (int): Return only top N features
            
        Returns:
            pd.DataFrame: Feature importance scores
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained.")
        
        model = self.trained_models[model_name]
        
        if not hasattr(model, 'feature_importances_'):
            raise ValueError(f"Model '{model_name}' does not support feature importance.")
        
        importances = model.feature_importances_
        
        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(len(importances))]
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        if top_n is not None:
            importance_df = importance_df.head(top_n)
        
        return importance_df
    
    def get_all_feature_importance(self, feature_names=None, top_n=None):
        """
        Get feature importance for all models that support it.
        
        Args:
            feature_names (list): Names of features
            top_n (int): Return only top N features
            
        Returns:
            dict: Feature importance DataFrames for each model
        """
        importance_dict = {}
        
        for model_name in self.trained_models:
            try:
                importance_dict[model_name] = self.get_feature_importance(
                    model_name, feature_names, top_n
                )
            except ValueError:
                continue
        
        return importance_dict
    
    def get_model_names(self):
        """
        Get names of all available models.
        
        Returns:
            list: List of model names
        """
        return list(self.models.keys())
