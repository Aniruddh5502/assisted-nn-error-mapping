"""
This file will hold all the paths, configuration details
"""

from pathlib import Path

# DIR PATHS
TEST_ROOT       =   Path(__file__).parents[1]
PROJECT_ROOT    =   Path(__file__).parents[3] 

DATA_DIR        =   TEST_ROOT / "data"
PLOTS_DIR       =   TEST_ROOT / "plots"
SRC_DIR         =   TEST_ROOT / "src"
UTILS_DIR       =   TEST_ROOT / "utils"

# DATASET
# unscaled
DATASET_MAIN    =   PROJECT_ROOT / "data" / "raw" / "inputs.csv" # this is unscaled data

dirs = [DATA_DIR, PLOTS_DIR, SRC_DIR, UTILS_DIR]

# Make the folders if they don't exist.
for dir in dirs:
    dir.mkdir(parents=True, exist_ok=True)
