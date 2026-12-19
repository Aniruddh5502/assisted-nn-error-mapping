"""
This file makes the paths and other things usable by other files
"""
# Imports
from pathlib import Path

TEST_ROOT       = Path(__file__).parents[1]
PROJECT_ROOT    = Path(__file__).parents[3]

core        =   TEST_ROOT   / "core"
data        =   TEST_ROOT   / "data"
checkpoints =   TEST_ROOT   / "checkpoints"
plots       =   TEST_ROOT   / "plots"
results     =   TEST_ROOT   / "results"
scripts     =   TEST_ROOT   / "scripts"
utils       =   TEST_ROOT   / "utils"

for i in [core, data, checkpoints, plots, results, scripts, utils]:
    i.mkdir(parents=True, exist_ok=True)
