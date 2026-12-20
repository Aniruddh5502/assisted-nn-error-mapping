"""
Plots for the GP error-surrogate experiment.

1. GP-Training-Curves.svg     : negative MLL + validation MSE per epoch
   (also produced by GPTrainer.plot(); this module keeps it together with
   the evaluation plots so main.py has one plotting entry point)
2. GP-Error-Correlation.svg   : per-target scatter actual vs predicted error
   with identity line (shows how closely GP predictions track true errors)
3. GP-Calibration.svg         : per-target 10-bin calibration curves
   (avg predicted error vs actual RMSE per bin + fitted calibration line)

Style follows tests/assisted_nn (same rcParams, #56B4E9 / #009E73 palette).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from gaussian_process.utils.paths import PLOTS_DIR
from gaussian_process.utils.data_loader import TARGET_COLS

# same style as assisted_nn plots
plt.rcParams.update({
    "font.family":"Anthropic Serif Web Text",
    "figure.figsize": (8, 4),
    "figure.dpi": 300,
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.titleweight": 400,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.titlesize": 16,
})

ACCENT = "#56B4E9"
GOOD = "#009E73"
BAD = "#D55E00"
PALETTE = ["#56B4E9", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#0072B2"]

SHORT_NAMES = {
    "max_stress_von_mises": "stress",
    "max_deformation": "deformation",
    "mode_1_freq": "mode 1",
    "mode_2_freq": "mode 2",
    "mode_3_freq": "mode 3",
    "mode_4_freq": "mode 4",
}


def _finish(fig, name, save=True):
    fig.tight_layout(pad=1.0)
    if save:
        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PLOTS_DIR / name, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return True


def plot_training_curves(train_loss: list, val_mse: list, save=True) -> bool:
    """Training nMLL and validation MSE per epoch."""
    epochs = range(1, len(train_loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, color=ACCENT, marker="o", markersize=4,
                 label="Train nMLL")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Negative Marginal Log-Likelihood")
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].grid(alpha=0.8)

    axes[1].plot(epochs, val_mse, color=GOOD, marker="o", markersize=4,
                 label="Val MSE")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Validation MSE (error space)")
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(alpha=0.8)

    fig.suptitle("GP Error Surrogate Training", y=1.02)
    return _finish(fig, "GP-Training-Curves.svg", save)


def plot_error_correlation(actual_error_df: pd.DataFrame,
                           predicted_error_df: pd.DataFrame,
                           spearman: pd.Series = None,
                           save=True) -> bool:
    """Per-target scatter: actual error vs predicted error (identity line)."""
    actual = actual_error_df.to_numpy()
    predicted = predicted_error_df.to_numpy()
    error_cols = [f"{t}_error" for t in TARGET_COLS]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (name, ax) in enumerate(zip(TARGET_COLS, axes.flat)):
        ax.scatter(actual[:, i], predicted[:, i], s=20, alpha=0.5,
                   color=PALETTE[i], edgecolor="black", linewidth=0.3)
        lim_max = max(actual[:, i].max(), predicted[:, i].max()) * 1.08
        ax.plot([0, lim_max], [0, lim_max], color="black", linestyle="--",
                linewidth=1.2, label="identity")
        ax.set_xlim(0, lim_max)
        ax.set_ylim(0, lim_max)
        title = SHORT_NAMES.get(name, name)
        if spearman is not None:
            title += f" (rho={spearman.iloc[i]:.2f})"
        ax.set_title(title)
        ax.set_xlabel("Actual error")
        ax.set_ylabel("GP predicted error")
        ax.legend(loc="upper left", frameon=True)
        ax.grid(alpha=0.5)

    fig.suptitle("GP Predicted Error vs Actual Error (test set)", y=1.0)
    return _finish(fig, "GP-Error-Correlation.svg", save)


def plot_calibration(bin_data: dict, summary: pd.DataFrame, save=True) -> bool:
    """Per-target calibration: bin-wise avg predicted vs actual RMSE + fit line."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (name, ax) in enumerate(zip(TARGET_COLS, axes.flat)):
        bins = bin_data[name]
        x = bins["avg_predicted_std"].to_numpy()
        y = bins["actual_rmse"].to_numpy()

        ax.scatter(x, y, s=45, color=PALETTE[i], edgecolor="black",
                   linewidth=0.5, zorder=3, label="bins")
        # fitted calibration line
        row = summary[summary["target"] == name].iloc[0]
        slope = float(row["calibration_slope"])
        intercept = float(row["calibration_intercept"])
        xs = np.linspace(0, x.max() * 1.08, 50)
        ax.plot(xs, slope * xs + intercept, color=BAD, linewidth=1.4,
                label=f"fit slope={slope:.2f}")

        lim = max(x.max(), y.max()) * 1.15
        ax.plot([0, lim], [0, lim], color="black", linestyle="--",
                linewidth=1.0, label="identity")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"{SHORT_NAMES.get(name, name)} (R2={row['r_squared']:.2f})")
        ax.set_xlabel("Avg predicted error (bin)")
        ax.set_ylabel("Actual RMSE (bin)")
        ax.legend(loc="upper left", frameon=True)
        ax.grid(alpha=0.5)

    fig.suptitle("GP Calibration: 10 quantile bins of predicted error", y=1.0)
    return _finish(fig, "GP-Calibration.svg", save)


if __name__ == "__main__":
    # smoke test with synthetic data
    rng = np.random.default_rng(0)
    n = 190
    actual = pd.DataFrame(rng.random((n, 6)) * 0.1,
                          columns=[f"{t}_error" for t in TARGET_COLS])
    pred = actual.to_numpy() * 0.8 + rng.normal(0, 0.01, (n, 6))
    pred_df = pd.DataFrame(pred, columns=[f"{t}_error" for t in TARGET_COLS])

    plot_training_curves(list(rng.random(40)), list(rng.random(40)))
    plot_error_correlation(actual, pred_df)
    bins = {}
    for t in TARGET_COLS:
        bins[t] = pd.DataFrame({
            "bin_id": range(10),
            "avg_predicted_std": np.linspace(0.01, 0.1, 10),
            "actual_rmse": np.linspace(0.01, 0.1, 10) * 0.9 + 0.005,
            "count": [19] * 10,
        })
    summary = pd.DataFrame([
        {"target": t, "calibration_slope": 0.9, "calibration_intercept": 0.005,
         "r_squared": 0.9, "mean_calib_error": 0.01}
        for t in TARGET_COLS
    ])
    plot_calibration(bins, summary)
    print("plots module smoke test OK")
