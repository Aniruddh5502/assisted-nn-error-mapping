"""
Data preparation for the GP error-surrogate experiment.

Fairness contract (tests/gaussian_process/README.md):
- The GP trains on exactly the same error data the assisted_nn ErrorMapper
  saw: assisted_nn/data/error_mapper_training.csv (scaled features + the
  unscaled errors E = |P - A| computed with the shared primary model) and
  validates on error_mapper_val.csv.
- Evaluation happens on assisted_nn/data/test_df.csv, the identical held-out
  split used for the assisted_nn report (190 rows).
Nothing is resplit or rescaled here. The earlier self-generated split CSVs
(train/error/valid/test + scale.json) were removed: they did not match the
assisted_nn splits (948/569/190/190) and would have broken head-to-head
comparability.
"""
import torch
import pandas as pd
from pathlib import Path
from rich.console import Console

# local imports
from gaussian_process.utils.paths import GP_TRAIN_FILE, GP_VAL_FILE, TEST_FILE

console = Console()

FEATURE_COLS = ["beam_width", "beam_length", "fillet_radius", "beam_height"]
TARGET_COLS = [
    "max_stress_von_mises",
    "max_deformation",
    "mode_1_freq",
    "mode_2_freq",
    "mode_3_freq",
    "mode_4_freq",
]
ERROR_COLS = [f"{t}_error" for t in TARGET_COLS]


def load_error_split(path: Path) -> pd.DataFrame:
    """Loads an assisted_nn error split (scaled features + 6 unscaled error columns)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared data file: {path}")
    df = pd.read_csv(path)
    required = FEATURE_COLS + ERROR_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def load_test_split(path: Path = TEST_FILE) -> pd.DataFrame:
    """Loads the shared held-out test split (scaled features + 6 scaled targets)."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared data file: {path}")
    df = pd.read_csv(path)
    required = FEATURE_COLS + TARGET_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def error_tensors(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Error split -> (X (N,4) float64, E (6,N) float64) for exact GP fitting."""
    x = torch.tensor(df[FEATURE_COLS].values, dtype=torch.float64)
    e = torch.tensor(df[ERROR_COLS].values, dtype=torch.float64).T
    return x, e


def test_tensors(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Test split -> (X (M,4) float32, A (M,6) float32) for the primary forward pass."""
    x = torch.tensor(df[FEATURE_COLS].values, dtype=torch.float32)
    a = torch.tensor(df[TARGET_COLS].values, dtype=torch.float32)
    return x, a


def expand_for_outputs(x: torch.Tensor, n_outputs: int) -> torch.Tensor:
    """Expands X (M,D) to (n_outputs,M,D) so a batched gpytorch model accepts it."""
    return x.unsqueeze(0).expand(n_outputs, *x.shape).contiguous()


def load_experiment_data() -> dict:
    """Loads the shared error train/val splits and the shared test split.

    Returns a dict of dataframes plus ready-to-use tensors:
    train/val: X (N,4) float64, E (6,N) float64 (error space)
    test:      X (M,4) float32, A (M,6) float32 (target space)
    """
    train_df = load_error_split(GP_TRAIN_FILE)
    val_df = load_error_split(GP_VAL_FILE)
    test_df = load_test_split(TEST_FILE)

    train_x, train_e = error_tensors(train_df)
    val_x, val_e = error_tensors(val_df)
    test_x, test_a = test_tensors(test_df)

    console.print("[#56B4E9]Shared data loaded (assisted_nn artifacts)[/]")
    console.print(f"  GP train : {train_df.shape[0]} rows ({GP_TRAIN_FILE.name})")
    console.print(f"  GP val   : {val_df.shape[0]} rows ({GP_VAL_FILE.name})")
    console.print(f"  test     : {test_df.shape[0]} rows ({TEST_FILE.name})")

    return {
        "train": {"df": train_df, "X": train_x, "E": train_e},
        "val": {"df": val_df, "X": val_x, "E": val_e},
        "test": {"df": test_df, "X": test_x, "A": test_a},
    }


if __name__ == "__main__":
    data = load_experiment_data()
    for split in ["train", "val"]:
        x, e = data[split]["X"], data[split]["E"]
        assert x.shape[0] == e.shape[1], f"{split}: row mismatch X={x.shape} E={e.shape}"
        assert e.shape[0] == 6, f"{split}: expected 6 error outputs, got {e.shape[0]}"
    x, a = data["test"]["X"], data["test"]["A"]
    assert x.shape[0] == a.shape[0], "test: row mismatch"
    assert x.shape[1] == 4 and a.shape[1] == 6
    print(f"Data loader OK. train={tuple(data['train']['E'].shape)}, "
          f"val={tuple(data['val']['E'].shape)}, test X={tuple(x.shape)} A={tuple(a.shape)}")
