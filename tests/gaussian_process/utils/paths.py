"""
This file will hold all the paths, configuration details
"""

from pathlib import Path

# DIR PATHS
TEST_ROOT       =   Path(__file__).parents[1]                    # tests/gaussian_process/
PROJECT_ROOT    =   Path(__file__).parents[3]                    # project root

DATA_DIR        =   TEST_ROOT / "data"
PLOTS_DIR       =   TEST_ROOT / "plots"
RESULTS_DIR     =   TEST_ROOT / "results"
SRC_DIR         =   TEST_ROOT / "src"
UTILS_DIR       =   TEST_ROOT / "utils"
MODEL_DIR       =   TEST_ROOT / "model"
REPORTS_DIR     =   PROJECT_ROOT / "reports"

# ------------------------------------------------------------------------
# Experiment artifacts (this test)
# ------------------------------------------------------------------------
PRIMARY_WEIGHTS_PATH   =   MODEL_DIR / "primary.pt"              # byte-identical copy of assisted_nn primary
GP_WEIGHTS_PATH        =   MODEL_DIR / "gp_error_surrogate.pt"  # trained GP checkpoint
TEST_PREDICTIONS_CSV   =   DATA_DIR  / "gp_test_predictions.csv" # test-set predictions (mean + std)
EXPERIMENT_REPORT      =   RESULTS_DIR / "gp_report.md"
PROJECT_REPORT         =   REPORTS_DIR  / "gp_report.md"

# ------------------------------------------------------------------------
# Shared assisted_nn artifacts (frozen; this is the head-to-head fairness
# contract: the GP sees exactly the data the assisted_nn ErrorMapper saw)
# ------------------------------------------------------------------------
ASSISTED_NN_DATA_DIR  =   TEST_ROOT.parent / "assisted_nn" / "data"

# GP training / validation data (features + |P - A| errors from the shared primary)
GP_TRAIN_FILE         =   ASSISTED_NN_DATA_DIR / "error_mapper_training.csv"
GP_VAL_FILE           =   ASSISTED_NN_DATA_DIR / "error_mapper_val.csv"
# Identical held-out evaluation split
TEST_FILE             =   ASSISTED_NN_DATA_DIR / "test_df.csv"

dirs = [DATA_DIR, PLOTS_DIR, RESULTS_DIR, SRC_DIR, UTILS_DIR, MODEL_DIR]

# Make the folders if they don't exist.
for dir in dirs:
    dir.mkdir(parents=True, exist_ok=True)
