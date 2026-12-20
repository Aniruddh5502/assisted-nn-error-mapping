"""
Evaluation of the GP error surrogate on the shared held-out test set.

Produces the three judging metrics (identical math to assisted_nn's
utils/analysis.py + src/main.py so numbers are comparable):
1. Correlation      : Spearman rho + p, Pearson rho + p per target
2. MAE / RMSE       : predicted error vs actual error per target
3. Calibration      : 10 quantile bins of predicted error (GP posterior
                      mean), avg predicted vs actual RMSE per bin, linear
                      fit slope / intercept / R^2 / mean calibration error.

The GP posterior std is also collected as a secondary indicator of what
the GP head believes its own uncertainty is, but the calibration metric
bins on the predicted error mean to stay comparable with assisted_nn.
"""
import torch
import gpytorch
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

from gaussian_process.utils.paths import (
    TEST_FILE,
    PRIMARY_WEIGHTS_PATH,
    TEST_PREDICTIONS_CSV,
)
from gaussian_process.utils.data_loader import (
    TARGET_COLS,
    FEATURE_COLS,
    load_test_split,
    test_tensors,
    expand_for_outputs,
)
from gaussian_process.src.models import Primary

from sklearn.linear_model import LinearRegression


def load_primary() -> Primary:
    """Loads the shared primary MLP weights (byte-identical to assisted_nn)."""
    model = Primary()
    model.load_state_dict(torch.load(PRIMARY_WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model


def get_actual_error_df(test_df: pd.DataFrame) -> pd.DataFrame:
    """Runs the shared primary on the test set; returns E = |P - A| per target."""
    test_x, test_a = test_tensors(test_df)
    model = load_primary()
    with torch.no_grad():
        preds = model(test_x).numpy()          # (M, 6)
    abs_error = np.abs(test_a.numpy() - preds)  # (M, 6)
    return pd.DataFrame(abs_error, columns=[f"{t}_error" for t in TARGET_COLS])


def get_predicted_error_df(test_df: pd.DataFrame,
                           model,
                           likelihood) -> pd.DataFrame:
    """GP posterior mean predicted error per target on the test features."""
    x = torch.tensor(test_df[FEATURE_COLS].values, dtype=torch.float64)  # (M, 4)
    x = expand_for_outputs(x, len(TARGET_COLS))                          # (6, M, 4)
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch_fast_pred():
        post = likelihood(model(x))            # (6, M)
        mean = post.mean.numpy().T             # (M, 6)
        std = post.variance.clamp_min(1e-12).sqrt().numpy().T  # (M, 6)
    pred_df = pd.DataFrame(mean, columns=[f"{t}_error" for t in TARGET_COLS])
    std_df = pd.DataFrame(std, columns=[f"{t}_std" for t in TARGET_COLS])
    return pd.concat([pred_df, std_df], axis=1)


class gpytorch_fast_pred:
    """gpytorch context: fast predictive variances for exact GP inference."""

    def __enter__(self):
        self._ctx = gpytorch.settings.fast_pred_var()
        return self._ctx.__enter__()

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)


# ======================================================================
# Metric 1: Correlation
# ======================================================================
def correlation_analysis(true_error: pd.DataFrame, pred_error: pd.DataFrame) -> dict:
    """Spearman + Pearson of predicted vs actual error per target."""
    try:
        true_np = true_error.to_numpy()
        pred_np = pred_error.to_numpy()
        results = []
        for i, name in enumerate(TARGET_COLS):
            rho_s, p_s = spearmanr(true_np[:, i], pred_np[:, i])
            rho_p, p_p = pearsonr(true_np[:, i], pred_np[:, i])
            results.append({
                "target": name,
                "spearman_rho": rho_s,
                "spearman_p": p_s,
                "pearson_rho": rho_p,
                "pearson_p": p_p,
            })
        return {"success": True, "content": pd.DataFrame(results), "error": None}
    except Exception as e:
        return {"success": False, "content": None, "error": e}


# ======================================================================
# Metric 2: MAE / RMSE
# ======================================================================
def mae_rmse_metrics(actual_error_df: pd.DataFrame,
                     predicted_error_df: pd.DataFrame) -> dict:
    """MAE and RMSE of predicted error vs actual error per target (normalized)."""
    try:
        prediction = predicted_error_df.to_numpy()
        actual = actual_error_df.to_numpy()
        abs_err = np.abs(prediction - actual)
        mae = np.mean(abs_err, axis=0)
        rmse = np.sqrt(np.mean(abs_err ** 2, axis=0))
        rows = [{"target": name,
                 "mae": round(float(mae[i]), 6),
                 "rmse": round(float(rmse[i]), 6)}
                for i, name in enumerate(TARGET_COLS)]
        return {"success": True,
                "content": {"per_target": pd.DataFrame(rows)},
                "error": None}
    except Exception as e:
        return {"success": False, "content": None, "error": e}


# ======================================================================
# Metric 3: Calibration (10 quantile bins on predicted error)
# ======================================================================
def calibration_metrics(actual_error_df: pd.DataFrame,
                        predicted_error_df: pd.DataFrame,
                        n_bins: int = 10) -> dict:
    """10-bin binned calibration: avg predicted error vs actual RMSE per bin.

    Same procedure as assisted_nn: bins are quantiles of predicted error;
    within each bin we compare avg predicted error against the RMSE of
    actual errors, then fit actual ~ slope * predicted + intercept.
    """
    try:
        prediction = predicted_error_df.to_numpy()
        actual = actual_error_df.to_numpy()
        abs_errors = np.abs(prediction - actual)

        all_bin_data = {}
        summary_results = []

        for i, name in enumerate(TARGET_COLS):
            pred_vals = prediction[:, i]

            percentiles = np.linspace(0, 100, n_bins + 1)
            bin_edges = np.percentile(pred_vals, percentiles)

            bin_rows = []
            bin_centers = []
            bin_actual_rmses = []

            for j in range(n_bins):
                if j < n_bins - 1:
                    mask = (pred_vals >= bin_edges[j]) & (pred_vals < bin_edges[j + 1])
                else:
                    mask = (pred_vals >= bin_edges[j]) & (pred_vals <= bin_edges[j + 1])

                n_in_bin = int(np.sum(mask))
                if n_in_bin == 0:
                    continue

                avg_pred = float(np.mean(pred_vals[mask]))
                actual_rmse = float(np.sqrt(np.mean(abs_errors[mask, i] ** 2)))

                bin_rows.append({
                    "bin_id": j,
                    "avg_predicted_std": round(avg_pred, 8),
                    "actual_rmse": round(actual_rmse, 8),
                    "count": n_in_bin,
                })
                bin_centers.append(avg_pred)
                bin_actual_rmses.append(actual_rmse)

            all_bin_data[name] = pd.DataFrame(bin_rows)

            if len(bin_centers) >= 2:
                X = np.array(bin_centers).reshape(-1, 1)
                y = np.array(bin_actual_rmses)
                reg = LinearRegression().fit(X, y)
                slope = float(reg.coef_[0])
                intercept = float(reg.intercept_)
                r_squared = float(reg.score(X, y))
                mean_calib_error = float(np.mean(np.abs(reg.predict(X) - y)))
            else:
                slope, intercept = 1.0, 0.0
                r_squared = 0.0
                mean_calib_error = float(np.mean(abs_errors[:, i]))

            summary_results.append({
                "target": name,
                "calibration_slope": round(slope, 6),
                "calibration_intercept": round(intercept, 8),
                "r_squared": round(r_squared, 6),
                "mean_calib_error": round(mean_calib_error, 8),
            })

        return {"success": True,
                "content": {"summary": pd.DataFrame(summary_results),
                            "bin_data": all_bin_data},
                "error": None}
    except Exception as e:
        return {"success": False, "content": None, "error": e}


if __name__ == "__main__":
    # smoke test on the shared test split with a dummy GP-free check:
    # actual errors from the primary must reproduce assisted_nn's error ranges
    test_df = load_test_split(TEST_FILE)
    actual_err = get_actual_error_df(test_df)
    print(actual_err.describe().loc[["min", "mean", "max"]].T)
    assert actual_err.shape == (len(test_df), 6)
    print("evaluator primitives OK")
