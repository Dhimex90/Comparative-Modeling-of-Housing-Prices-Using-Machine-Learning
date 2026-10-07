"""
Model evaluation and visualization module
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error
)
import os

sns.set_style("whitegrid")

class ModelEvaluator:
    """
    Evaluate and compare machine learning models
    """
    
    def __init__(self, results_path="results/"):
        """
        Initialize evaluator.
        
        Args:
            results_path (str): Path to save results
        """
        self.results_path = Path(results_path).resolve()
        self.results_path.mkdir(parents=True, exist_ok=True)
        self.evaluation_results = {}
    
    def calculate_metrics(self, y_true, y_pred, model_name):
        """
        Calculate evaluation metrics.
        
        Args:
            y_true (np.ndarray): True target values
            y_pred (np.ndarray): Predicted target values
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary of metrics
        """
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        
        metrics = {
            'Model': model_name,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE': mape
        }
        
        self.evaluation_results[model_name] = metrics
        return metrics
    
    def evaluate_all(self, predictions_dict, y_true, verbose=True):
        """
        Evaluate all models.
        
        Args:
            predictions_dict (dict): Dictionary of predictions for each model
            y_true (np.ndarray or pd.Series): True target values
            verbose (bool): Print results
            
        Returns:
            pd.DataFrame: Evaluation results for all models
        """
        results = []
        
        for model_name, y_pred in predictions_dict.items():
            metrics = self.calculate_metrics(y_true, y_pred, model_name)
            results.append(metrics)
        
        results_df = pd.DataFrame(results)
        
        if verbose:
            self.print_results(results_df)
        
        return results_df
    
    def print_results(self, results_df):
        """
        Print evaluation results in a formatted table.
        
        Args:
            results_df (pd.DataFrame): Evaluation results
        """
        print("\n" + "="*80)
        print("MODEL EVALUATION RESULTS")
        print("="*80)
        
        # Display full precision
        pd.set_option('display.float_format', '{:.6f}'.format)
        print(results_df.to_string(index=False))
        
        print("\n" + "-"*80)
        print("Best Models:")
        print(f"  Lowest MSE: {results_df.loc[results_df['MSE'].idxmin(), 'Model']} "
              f"({results_df['MSE'].min():.6f})")
        print(f"  Highest R²: {results_df.loc[results_df['R²'].idxmax(), 'Model']} "
              f"({results_df['R²'].max():.6f})")
        print(f"  Lowest MAE: {results_df.loc[results_df['MAE'].idxmin(), 'Model']} "
              f"({results_df['MAE'].min():.6f})")
        print("="*80 + "\n")
        
        return results_df
    
    def save_results(self, results_df, filename="evaluation_results.csv"):
        """
        Save evaluation results to CSV.
        
        Args:
            results_df (pd.DataFrame): Evaluation results
            filename (str): Filename to save
        """
        filepath = self.results_path / filename
        results_df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")
    
    def plot_model_comparison(self, results_df, metric='R²', figsize=(12, 6)):
        """
        Plot model comparison for a specific metric.
        
        Args:
            results_df (pd.DataFrame): Evaluation results
            metric (str): Metric to plot
            figsize (tuple): Figure size
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(results_df)))
        bars = ax.bar(results_df['Model'], results_df[metric], color=colors, edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric, fontsize=12, fontweight='bold')
        ax.set_title(f'Model Comparison - {metric}', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        # Save figure
        metric_key = metric.lower().replace('²', '2').replace(' ', '_')
        filepath = self.results_path / f'model_comparison_{metric_key}.png'
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"Figure saved to {filepath}")
        plt.show()
    
    def plot_all_metrics(self, results_df):
        """
        Plot all metrics for comparison.
        
        Args:
            results_df (pd.DataFrame): Evaluation results
        """
        metrics = ['MSE', 'RMSE', 'MAE', 'R²']
        
        # Normalize metrics for visualization (except R²)
        plot_data = results_df.copy()
        for metric in ['MSE', 'RMSE', 'MAE']:
            if metric in plot_data.columns:
                plot_data[metric] = plot_data[metric] / plot_data[metric].max()
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.ravel()
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(plot_data)))
        
        for idx, metric in enumerate(metrics):
            if metric not in plot_data.columns:
                continue
            
            ax = axes[idx]
            bars = ax.bar(plot_data['Model'], plot_data[metric], color=colors, edgecolor='black', linewidth=1.5)
            
            ax.set_xlabel('Model', fontsize=11, fontweight='bold')
            ax.set_ylabel(metric, fontsize=11, fontweight='bold')
            ax.set_title(f'{metric}', fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
            
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        # Save figure
        filepath = self.results_path / 'all_metrics_comparison.png'
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"Figure saved to {filepath}")
        plt.show()
    
    def plot_predictions_vs_actual(self, y_true, predictions_dict, figsize=(16, 10)):
        """
        Plot predictions vs actual values for all models.
        
        Args:
            y_true (np.ndarray): True target values
            predictions_dict (dict): Dictionary of predictions for each model
            figsize (tuple): Figure size
        """
        n_models = len(predictions_dict)
        n_cols = 2
        n_rows = (n_models + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        
        if n_models == 1:
            axes = [axes]
        else:
            axes = axes.ravel()
        
        for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
            ax = axes[idx]
            
            # Scatter plot
            ax.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
            
            # Perfect prediction line
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Values ($1000s)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Predicted Values ($1000s)', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save figure
        filepath = self.results_path / 'predictions_vs_actual.png'
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"Figure saved to {filepath}")
        plt.show()
    
    def plot_residuals(self, y_true, predictions_dict, figsize=(16, 10)):
        """
        Plot residuals for all models.
        
        Args:
            y_true (np.ndarray): True target values
            predictions_dict (dict): Dictionary of predictions for each model
            figsize (tuple): Figure size
        """
        n_models = len(predictions_dict)
        n_cols = 2
        n_rows = (n_models + 1) // 2
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        
        if n_models == 1:
            axes = [axes]
        else:
            axes = axes.ravel()
        
        for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
            ax = axes[idx]
            residuals = y_true - y_pred
            
            # Scatter plot of residuals
            ax.scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
            ax.axhline(y=0, color='r', linestyle='--', lw=2)
            
            ax.set_xlabel('Predicted Values ($1000s)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Residuals ($1000s)', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name}', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save figure
        filepath = self.results_path / 'residuals_plot.png'
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"Figure saved to {filepath}")
        plt.show()
    
    def plot_feature_importance(self, importance_dict, figsize=(14, 8)):
        """
        Plot feature importance for models that support it.
        
        Args:
            importance_dict (dict): Dictionary of feature importance DataFrames
            figsize (tuple): Figure size
        """
        n_models = len(importance_dict)
        
        fig, axes = plt.subplots(n_models, 1, figsize=figsize)
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, importance_df) in enumerate(importance_dict.items()):
            ax = axes[idx]
            
            # Plot top features
            importance_df_top = importance_df.head(10)
            colors = plt.cm.viridis(np.linspace(0, 1, len(importance_df_top)))
            
            ax.barh(importance_df_top['Feature'], importance_df_top['Importance'], color=colors, edgecolor='black', linewidth=1.5)
            ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
            ax.set_title(f'{model_name} - Top 10 Features', fontsize=12, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)
            
            # Add value labels
            for i, v in enumerate(importance_df_top['Importance']):
                ax.text(v, i, f' {v:.4f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        # Save figure
        filepath = os.path.join(self.results_path, 'feature_importance.png')
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        print(f"Figure saved to {filepath}")
        plt.show()
