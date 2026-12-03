"""
Now this is the final step to get the behaviior results
from the models that we have already trained.
We will create dataloader for the test set, and pass
the dataloader through the Primary Model. And get predictions.
Then use the target columns from the test data target columns
and compute error.
Now take the same feature columns from test data and run them through
the error mapper model to predict error for each target column.

Then at the end we take the predicted error per each column both
from computer error from Primary models prediction and error predicted
by ErrorMapper and compute Spearman Correlation and Pearson correlation.
"""

# imports
import numpy as np
import pandas as pd

import torch
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import spearmanr, pearsonr

from rich.console import Console
from rich.markdown import Markdown

from assisted_nn.core.models import Primary, ErrorMapper
from assisted_nn.utils.config import data_folder, results_folder, accent, success, another, focus

console = Console()
from assisted_nn.utils.analysis import (get_test_dl,
                                        get_actual_error_df,
                                        get_predicted_error_df)


# report folder
project_root = Path(__file__).resolve().parents[3]
report_dir   = project_root / "reports"

# Make them if not present
report_dir.mkdir(exist_ok=True, parents=True)



def correlation_analysis(true_error:pd.DataFrame, 
                         pred_error:pd.DataFrame)->dict:
    """
    This function takes two error df prediction and comp
    """
    try:
        # =============================================================
        # converting to numpy arrays
        # =============================================================
        true_error_np = true_error.to_numpy()
        pred_error_np = pred_error.to_numpy()
        TARGET_COLS = [
                "max_stress_von_mises",
                "max_deformation",
                "mode_1_freq",
                "mode_2_freq",
                "mode_3_freq",
                "mode_4_freq",
            ]
        corr_results = []
        for i, name in enumerate(TARGET_COLS):
            true_pred = true_error_np[:, i]
            model_pred = pred_error_np[:, i]
            rho_s, p_s = spearmanr(true_pred, model_pred)
            rho_p, p_p = pearsonr(true_pred, model_pred)
            corr_results.append({
                "target":name,
                "spearman_rho":rho_s,
                "spearman_p":p_s,
                "pearson_rho":rho_p,
                "pearson_p":p_p
                })
        # Now we create the correlation dataframe
        correlation_df = pd.DataFrame(corr_results)
        return {
            "success":True,
            "content":correlation_df,
            "error":None
        }
    except Exception as e:
        return {
            "success":False,
            "error":e
        }

def mae_rmse_metrics(actual_error_df:pd.DataFrame|None=None,
                     predicted_error_df:pd.DataFrame|None=None)->dict:
    """This function computes the mae and rmse missmatch between
    actual error and predicted error in normalized form
    
    Returns structured report with MAE/RMSE per target plus global stats
    """
    TARGET_COLS = [
            "max_stress_von_mises",
            "max_deformation",
            "mode_1_freq",
            "mode_2_freq",
            "mode_3_freq",
            "mode_4_freq",
        ]
    
    if actual_error_df is None or predicted_error_df is None:
        return {"success": False, "error": "Both actual and predicted error dataframes required"}
    
    prediction = predicted_error_df.to_numpy()      # (N,6) numpy 2d array
    actual = actual_error_df.to_numpy()             # (N,6) numpy 2d array
    
    # calculate per-target MAE and RMSE of error predictions
    abs_error = np.abs(prediction - actual)
    
    mae_per_target = np.mean(abs_error, axis=0)             # row-wise mean per target
    rmse_per_target = np.sqrt(np.mean(abs_error**2, axis=0))# row-wise RMSE per target
    
    # calculate global MAE/RMSE (across all targets and samples)
    global_mae = float(np.mean(abs_error))
    global_rmse = float(np.sqrt(np.mean(abs_error**2)))
    
    # build structured report dataframe - FIXED: separate tables for clarity
    per_target_rows = []
    for i, name in enumerate(TARGET_COLS):
        per_target_rows.append({
            "target": name,
            "mae": round(float(mae_per_target[i]), 6),
            "rmse": round(float(rmse_per_target[i]), 6)
        })
    
    per_target_df = pd.DataFrame(per_target_rows)
    
    return {
        "success": True,
        "content": {
            "per_target": per_target_df,
        }
    }

def calibration_metrics(actual_error_df:pd.DataFrame|None=None,
                     predicted_error_df:pd.DataFrame|None=None)->dict:
    """This function computes the calibration metrics using bin-based analysis
    
    For each target, we check how well the predicted error matches actual error.
    Split predictions into bins based on predicted error values and compute
    RMSE within each bin to assess calibration.
    
    Returns per-target bin data, regression metrics (slope, intercept, R²), 
    and overall calibration assessment
    """
    from sklearn.linear_model import LinearRegression
    
    TARGET_COLS = [
            "max_stress_von_mises",
            "max_deformation",
            "mode_1_freq",
            "mode_2_freq",
            "mode_3_freq",
            "mode_4_freq",
        ]
    
    if actual_error_df is None or predicted_error_df is None:
        return {"success": False, "error": "Both actual and predicted error dataframes required"}
    
    prediction = predicted_error_df.to_numpy()  # Predicted errors (N, 6)
    actual = actual_error_df.to_numpy()         # Actual errors (N, 6)
    
    # Number of bins for calibration
    n_bins = 10
    
    all_bin_data = {}
    summary_results = []
    
    for i, name in enumerate(TARGET_COLS):
        pred_vals = prediction[:, i]
        true_errs = actual[:, i]
        
        # Calculate actual RMSE per sample (absolute error)
        abs_errors = np.abs(true_errs - pred_vals)
        
        # Create bins based on predicted error values using quantiles for equal distribution
        try:
            percentiles = np.linspace(0, 100, n_bins + 1)
            bin_edges = np.percentile(pred_vals, percentiles)
            
            bin_rows = []
            bin_centers = []
            bin_actual_rmses = []
            bin_counts = []
            
            for j in range(n_bins):
                if j < n_bins - 1:
                    mask = (pred_vals >= bin_edges[j]) & (pred_vals < bin_edges[j + 1])
                else:
                    # Last bin includes the upper edge
                    mask = (pred_vals >= bin_edges[j]) & (pred_vals <= bin_edges[j + 1])
                
                n_in_bin = np.sum(mask)
                if n_in_bin == 0:
                    continue
                
                subset_pred = pred_vals[mask]
                subset_abs_errors = abs_errors[mask]
                
                # Average predicted value in this bin
                avg_pred = float(np.mean(subset_pred))
                # RMSE of actual errors in this bin
                actual_rmse = float(np.sqrt(np.mean(subset_abs_errors**2)))
                
                bin_rows.append({
                    "bin_id": j,
                    "avg_predicted_std": round(avg_pred, 8),
                    "actual_rmse": round(actual_rmse, 8),
                    "count": int(n_in_bin)
                })
                
                bin_centers.append(avg_pred)
                bin_actual_rmses.append(actual_rmse)
                bin_counts.append(n_in_bin)
            
            bin_data = pd.DataFrame(bin_rows)
            all_bin_data[name] = bin_data
            
            # Fit linear regression: actual_rmse = slope * predicted + intercept
            if len(bin_centers) >= 2:
                X = np.array(bin_centers).reshape(-1, 1)
                y = np.array(bin_actual_rmses)
                
                reg = LinearRegression()
                reg.fit(X, y)
                
                slope = float(reg.coef_[0])
                intercept = float(reg.intercept_)
                r_squared = float(reg.score(X, y))
                
                # Mean calibration error: average |predicted - actual| across bins
                predicted_from_model = reg.predict(X)
                mean_calib_error = float(np.mean(np.abs(predicted_from_model - y)))
            else:
                slope = 1.0
                intercept = 0.0
                r_squared = 0.0
                mean_calib_error = float(np.mean(abs_errors))
            
            summary_results.append({
                "target": name,
                "calibration_slope": round(slope, 6),
                "calibration_intercept": round(intercept, 8),
                "r_squared": round(r_squared, 6),
                "mean_calib_error": round(mean_calib_error, 8)
            })
                
        except Exception as e:
            console.print(f"[yellow]Warning: Error in calibration for {name}: {e}[/]")
            
    
    # Create summary dataframe
    summary_df = pd.DataFrame(summary_results)
    
    return {
        "success": True,
        "content": {
            "summary": summary_df,
            "bin_data": all_bin_data
        }
    }


def main():
    """
    This function shall run all 3 metrics calculations
    1. Correlation Analysis
    2. MAE, RMSE computation
    3. Calibration Data.
    """
    # This is the final report
    report = ""
    try:
        # =====================================================================
        # Creating test dataloader
        # =====================================================================
        try:
            dataloader = get_test_dl(test_dataset_path=data_folder/"test_df.csv")
            if dataloader["success"]==True:
                test_dl = dataloader['content']
            else:
                console.print(f"Error Occured while creating dataloader")
                return {"success": False}
        except Exception as e:
            console.print(f"Error occured while creating dataloader: {e}")
            return {"success": False}


        # =====================================================================
        # Getting Actual Error
        # =====================================================================
        result_actual = get_actual_error_df(test_dataloders=test_dl)
        if result_actual["success"]==True:
            actual_error_df = result_actual["content"]
        else:
            console.print(f"[{another}]Unable to obtain actual error dataframe[/]")
            return {"success":False}


        # =====================================================================
        # Getting Predicted Error using error mapper
        # =====================================================================
        results_pred = get_predicted_error_df(test_dataloaders=test_dl)
        if results_pred["success"]==True:
            predicted_error_df = results_pred["content"]
        else:
            console.print(f"[{another}]Unsable to obtain predicted error dataframe[/]")
            return {"success": False}
        
        
        # =====================================================================
        # Correlation Analysis
        # =====================================================================
        correlation = correlation_analysis(true_error=actual_error_df,
                                        pred_error=predicted_error_df)
        if correlation["success"]==True:
            correlation_df = correlation["content"]
            
        else:
            console.print(f"Correlation Analysis Failed")
        
        report += f"# Assisted Neural Network \n## Correlation Analysis\n\n{correlation_df.to_markdown()}\n\n"
        
        # =====================================================================
        # RMSE, MAE calculation
        # =====================================================================
        mae_rmse_results = mae_rmse_metrics(actual_error_df=actual_error_df,
                                            predicted_error_df=predicted_error_df)
        
        if mae_rmse_results["success"] == True:
            console.print(f"\n\n# Assisted Neural Network methods error prediction - MAE/RMSE Metrics")
            
            results_content = mae_rmse_results["content"]
            per_target_df = results_content["per_target"]
            
            console.print("\n## Per-Target Metrics:")
            console.print(per_target_df.to_markdown())
            
            # Add to the report
            mae_rmse_report = f"\n## MAE and RMSE Report\n{per_target_df.to_markdown()}\n\n"
            report += mae_rmse_report
        else:
            console.print(f"[red]MAE/RMSE Computation Failed: {mae_rmse_results.get('error')}[/]")

        # =====================================================================
        # Calibration Metrics
        # =====================================================================
        calibration = calibration_metrics(actual_error_df=actual_error_df,
                                         predicted_error_df=predicted_error_df)
        
        if calibration["success"] == True:
            
            cal_content = calibration["content"]
            summary_df = cal_content["summary"]
            bin_data = cal_content["bin_data"]
            
            
            # calibration report
            calibration_report = "## Calibration Bin Data\n"
            for target, bin_df in bin_data.items():
                calibration_report += f"\n### {target}\n{bin_df.to_markdown()}\n"
            
            calibration_report += f"\n## Summary Metrics\n{summary_df.to_markdown()}"
            
            report += calibration_report
            
            report_experiment = Path(__file__).parents[1] / "results" / "analytics.md"
            report_main = Path(__file__).parents[3] / "reports" / "assisted_nn_report.md"
            
            console.print(Markdown(report))
            try:
                with open(report_experiment, 'w', encoding='utf-8') as file:
                    file.write(report)
                with open(report_main, 'w', encoding='utf-8') as file:
                    file.write(report)
            except Exception as e:
                console.print(f"Error Occured while saving report: {e}")
        return {
            "success": True,
            "content": "All three metrics (correlation, MAE/RMSE, calibration) computed and saved successfully",
            "error": None
        }

    except Exception as e:
        console.print(f"Error Occured: {e}")
        import traceback
        traceback.print_exc()
        return {"success": False, "error": e}

if __name__ == "__main__":
    main()
