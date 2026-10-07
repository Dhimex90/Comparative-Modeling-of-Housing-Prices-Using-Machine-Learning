# Configuration file for R housing price prediction project

# Data configuration
DATA_PATH <- "data/boston_housing.csv"
TRAIN_TEST_SPLIT <- 0.406  # 300 training, 206 testing out of 506

# Random seed for reproducibility
RANDOM_SEED <- 42

# Feature names for Boston Housing Dataset
FEATURE_NAMES <- c(
  'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS',
  'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
)

TARGET_NAME <- 'MEDV'

# Visualization configuration
PROJECT_ROOT <- normalizePath(file.path(dirname(normalizePath(sys.frames()[[1]]$ofile)), ".."), winslash = "/", mustWork = FALSE)
PORTFOLIO_ROOT <- file.path(PROJECT_ROOT, "portfolio")
PORTFOLIO_R_DIR <- file.path(PORTFOLIO_ROOT, "r")
PORTFOLIO_SHARED_DIR <- file.path(PORTFOLIO_ROOT, "shared")
RESULTS_PATH <- PORTFOLIO_R_DIR
PLOT_WIDTH <- 12
PLOT_HEIGHT <- 8
PLOT_DPI <- 100

# Model parameters
MODEL_PARAMS <- list(
  random_forest = list(
    ntree = 500,
    importance = TRUE,
    localImp = TRUE
  ),
  gbm = list(
    n.trees = 10000,
    interaction.depth = 5,
    shrinkage = 0.1,
    verbose = FALSE
  ),
  regression_tree = list(
    method = "anova"
  ),
  bagging = list(
    ntree = 100
  )
)

# Set random seed
set.seed(RANDOM_SEED)
