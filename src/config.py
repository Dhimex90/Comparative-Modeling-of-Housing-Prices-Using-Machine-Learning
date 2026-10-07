"""
Configuration file for housing price prediction project
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data configuration
DATA_PATH = str(PROJECT_ROOT / "data" / "boston_housing.csv")
TRAIN_TEST_SPLIT = 0.406  # 300 training, 206 testing out of 506

# Random seed for reproducibility
RANDOM_STATE = 42

# Model configurations
MODEL_CONFIGS = {
    'random_forest': {
        'n_estimators': 500,
        'random_state': RANDOM_STATE,
        'oob_score': True,
        'n_jobs': -1,
    },
    'gbm': {
        'n_estimators': 10000,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': RANDOM_STATE,
        'verbose': 0,
    },
    'regression_tree': {
        'random_state': RANDOM_STATE,
    },
    'bagging': {
        'n_estimators': 100,
        'random_state': RANDOM_STATE,
        'n_jobs': -1,
    }
}

# Feature names for Boston Housing Dataset
FEATURE_NAMES = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
    'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
]

TARGET_NAME = 'MEDV'

# Visualization configuration
RESULTS_PATH = str(PROJECT_ROOT / "results")
PLOT_FIGSIZE = (12, 8)
PLOT_DPI = 100


def get_portfolio_paths(project_root=None):
    """Return the shared portfolio output directories for both workflows."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    return {
        "root": root / "portfolio",
        "python": root / "portfolio" / "python",
        "r": root / "portfolio" / "r",
        "shared": root / "portfolio" / "shared",
    }


def ensure_portfolio_dirs(project_root=None):
    """Create the portfolio directories if they do not exist."""
    paths = get_portfolio_paths(project_root)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
