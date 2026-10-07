"""
Utility module for saving and loading models
"""

import os
import pickle
import json
from datetime import datetime

def save_model(model, model_name, save_path="models/"):
    """
    Save a trained model to disk.
    
    Args:
        model: Trained model object
        model_name (str): Name of the model
        save_path (str): Path to save the model
    """
    os.makedirs(save_path, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{model_name}_{timestamp}.pkl"
    filepath = os.path.join(save_path, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved to {filepath}")
    return filepath

def load_model(filepath):
    """
    Load a trained model from disk.
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Loaded model object
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    
    print(f"Model loaded from {filepath}")
    return model

def save_results_json(results_dict, filename="results.json", save_path="results/"):
    """
    Save results to JSON file.
    
    Args:
        results_dict (dict): Results to save
        filename (str): Filename for results
        save_path (str): Path to save results
    """
    os.makedirs(save_path, exist_ok=True)
    
    filepath = os.path.join(save_path, filename)
    
    with open(filepath, 'w') as f:
        json.dump(results_dict, f, indent=4)
    
    print(f"Results saved to {filepath}")
    return filepath

def load_results_json(filepath):
    """
    Load results from JSON file.
    
    Args:
        filepath (str): Path to the results file
        
    Returns:
        dict: Loaded results
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Results file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        results = json.load(f)
    
    print(f"Results loaded from {filepath}")
    return results
