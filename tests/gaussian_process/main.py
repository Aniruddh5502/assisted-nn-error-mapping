"""
Gaussian Process error-surrogate experiment: orchestration.

Pipeline (mirrors assisted_nn end to end for a fair head-to-head):
1. Load shared assisted_nn artifacts:
   - error_mapper_training.csv (569 rows) + error_mapper_val.csv (190 rows)
     -> GP trains/validates on exactly what the assisted_nn ErrorMapper saw
   - test_df.csv (190 rows) -> identical held-out evaluation split
   - model/primary.pt (byte-identical copy) -> forward pass for actual errors
2. Train the batched exact GP (RBF + linear mean, one head per target error,
   full-batch Adam lr 0.1 on the MLL, 500 epochs, seed 41,
   best-val-MSE checkpointing). The budget is set for MLL convergence;
   the assisted_nn 40-step MLP budget leaves the GP at initialization
   (underfit). Same data, same model-selection rule, so head-to-head stays
   fair.
3. Evaluate on the shared test set: the three judging metrics
   (correlation, MAE/RMSE, calibration) with math identical to assisted_nn.
4. Code-generate the report in the assisted_nn report format (see
   reports/assisted_nn_report.md) into tests/gaussian_process/results/
   gp_report.md and reports/gp_report.md. Only this experiment's own
   numbers are reported; cross-experiment comparisons are run separately.

Run:
    $env:PYTHONPATH="tests"; python -m gaussian_process.main
"""
import pandas as pd
from rich.console import Console
from rich.markdown import Markdown

from gaussian_process.utils.paths import (
    EXPERIMENT_REPORT,
    PROJECT_REPORT,
    TEST_PREDICTIONS_CSV,
)
from gaussian_process.utils.data_loader import (
    load_experiment_data,
    TARGET_COLS,
    FEATURE_COLS,
)
from gaussian_process.src.gp_trainer import GPTrainer
from gaussian_process.src import plots
from gaussian_process.src.evaluator import (
    get_actual_error_df,
    get_predicted_error_df,
    correlation_analysis,
    mae_rmse_metrics,
    calibration_metrics,
)

console = Console()


def build_report(correlation_df: pd.DataFrame,
                 mae_rmse_df: pd.DataFrame,
                 summary_df: pd.DataFrame,
                 bin_data: dict) -> str:
    """Assembles the markdown report in the assisted_nn report format:
    title, Correlation Analysis, MAE and RMSE Report, Calibration Bin Data
    (one table per target) and Summary Metrics. Only numbers produced by
    this experiment are reported."""
    report = ("# Gaussian Process Error Surrogate \n"
              f"## Correlation Analysis\n\n{correlation_df.to_markdown()}\n\n")
    report += f"\n## MAE and RMSE Report\n{mae_rmse_df.to_markdown()}\n\n"

    calibration_report = "## Calibration Bin Data\n"
    for target, bin_df in bin_data.items():
        calibration_report += f"\n### {target}\n{bin_df.to_markdown()}\n"
    calibration_report += f"\n## Summary Metrics\n{summary_df.to_markdown()}"
    report += calibration_report
    return report


def main() -> dict:
    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    console.print("[bold]Step 1: loading shared data[/]")
    data = load_experiment_data()

    # ------------------------------------------------------------------
    # 2. GP training
    # ------------------------------------------------------------------
    console.print("[bold]Step 2: training GP error surrogate[/]")
    trainer = GPTrainer(train_x=data["train"]["X"], train_e=data["train"]["E"],
                        val_x=data["val"]["X"], val_e=data["val"]["E"])
    history = trainer.train()

    # training curves plot
    plots.plot_training_curves(history["train_loss"], history["val_mse"])

    # sanity report on train + val splits (per-target MAE/RMSE of the GP)
    console.print("\n[bold]Sanity report: GP error prediction quality[/]")
    trainer.evaluate_split(data["train"]["X"], data["train"]["E"], "Train")
    trainer.evaluate_split(data["val"]["X"], data["val"]["E"], "Val")

    # ------------------------------------------------------------------
    # 3. Evaluation on the shared test set
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 3: evaluating on the shared test set[/]")
    test_df = data["test"]["df"]
    actual_error_df = get_actual_error_df(test_df)
    pred_and_std_df = get_predicted_error_df(test_df, trainer.model,
                                             trainer.likelihood)
    predicted_error_df = pred_and_std_df[[f"{t}_error" for t in TARGET_COLS]]

    # persist test-set predictions for reproducibility
    out = test_df[FEATURE_COLS].copy()
    for t in TARGET_COLS:
        out[f"{t}_error"] = actual_error_df[f"{t}_error"].to_numpy()
        out[f"{t}_gp_pred"] = predicted_error_df[f"{t}_error"].to_numpy()
        out[f"{t}_gp_std"] = pred_and_std_df[f"{t}_std"].to_numpy()
    out.to_csv(TEST_PREDICTIONS_CSV, index=False)

    # three judging metrics (identical math to assisted_nn)
    corr = correlation_analysis(actual_error_df, predicted_error_df)
    mae_rmse = mae_rmse_metrics(actual_error_df, predicted_error_df)
    calibration = calibration_metrics(actual_error_df, predicted_error_df)

    if not (corr["success"] and mae_rmse["success"] and calibration["success"]):
        console.print("[red]Metric computation failed[/]")
        return {"success": False, "error": "metric computation failed"}

    correlation_df = corr["content"]
    mae_rmse_df = mae_rmse["content"]["per_target"]
    summary_df = calibration["content"]["summary"]
    bin_data = calibration["content"]["bin_data"]

    console.print("\n## Correlation:")
    console.print(correlation_df.to_markdown())
    console.print("\n## MAE/RMSE:")
    console.print(mae_rmse_df.to_markdown())
    console.print("\n## Calibration summary:")
    console.print(summary_df.to_markdown())

    # evaluation plots (this experiment only)
    plots.plot_error_correlation(actual_error_df, predicted_error_df,
                                 spearman=correlation_df["spearman_rho"])
    plots.plot_calibration(bin_data, summary_df)

    # ------------------------------------------------------------------
    # 4. Report generation (code-generated, assisted_nn format)
    # ------------------------------------------------------------------
    console.print("\n[bold]Step 4: generating report[/]")
    report = build_report(correlation_df, mae_rmse_df, summary_df, bin_data)
    EXPERIMENT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PROJECT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    with open(PROJECT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)

    console.print(Markdown(report))
    console.print(f"[green]Report saved: {EXPERIMENT_REPORT}[/]")
    console.print(f"[green]Report saved: {PROJECT_REPORT}[/]")

    return {"success": True,
            "content": {"correlation": correlation_df,
                        "mae_rmse": mae_rmse_df,
                        "calibration": summary_df},
            "error": None}


if __name__ == "__main__":
    main()
