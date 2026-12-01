"""
This is the main orchastrator. It
1. Trains
2. Evaluates (Correlation, MAE(% + physical Unit), calibration plot)
3. Saves report
"""
# imports
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from scipy.stats import spearmanr, pearsonr
from scipy import stats
from ensemble_test.utils.data_processing import prepare_data
from ensemble_test.utils.paths import TEST_ROOT, PROJECT_ROOT,  checkpoints, results, data
from ensemble_test.core.model import Ensemble
from ensemble_test.core.trainer import EnsembleTrainer, create_dataloaders

def train_ensemble(
    ensemble_size:int=10,
    lr:float=0.001,
    epochs:int=100,
    batch_size:int=32,
    patience:int=50,
    training_ratio:float=0.7,
    val_ratio:float=0.15,
    seed:int=42,
    device:str="cpu",
    )->dict:
    
    # preparing data
    console.print("[x][dim]  Preparing Data[/]")
    try:
        train_df, val_df, test_df, bounds = prepare_data(train_ratio=training_ratio, val_ratio=val_ratio, seed=seed)
    except Exception as e:
        console.print(f"[x][dim]  Data Preparation Failed. ERROR: {e}")
        return {
            "success":False
        }
    
    # creating dataloaders
    console.print("[x][dim]  Creating dataloaders[/]")
    try:
        train_loader, val_loader, test_loader = create_dataloaders(train_df=train_df, val_df=val_df, test_df=test_df, batch_size=batch_size, device=device)
    except Exception as e:
        console.print(f"[x][dim]  Dataloader creation failed[/]")
        return {
            "success":False
        }
    
    # Building Ensemble
    ensemble = Ensemble(ensemble_size=ensemble_size)
    console.print(f"[x][dim]  Ensemble: {ensemble_size} models, {sum(p.numel() for p in ensemble.parameters())} Total params[/]")
    
    # Training
    trainer = EnsembleTrainer(ensemble=ensemble, lr=lr, device=device)
    try:
        history = trainer.fit(train_loader=train_loader, val_loader=val_loader, epochs=epochs, patience=patience)
    except KeyboardInterrupt:
        console.print("[x][dim]xx Inturrupted xx[/]")
        return {
            "success":False
        }
    except Exception as e:
        console.print(f"[x][dim]  Training Failed. ERROR: {e}")
        return {
            "success":False
        }
        
    # save test set for evaluation
    try:
        test_df.to_csv(data / "test.csv", index=False)
    except Exception as e:
        console.print(f"[x][dim]Test Data saving failed: ERROR {e}[/]")
        return {
            "success":False
        }
    return {
        "success":True,
        "content":{
                "history":history,
                "training_ratio":training_ratio,
                "val_ratio":val_ratio,
                "bounds":bounds,
                "test_loader":test_loader,
            },
        "error":None,
    }

def plot_calibration_curve()->dict:
    """This function takes the bin data from calibration and plots them
    And stores them in ensemble_test/plots/ folder"""
    
    return {
        "success":True,
        "content":"stub",
        "error":None,
    }

def evaluation(ensemble_size:int=10, 
               device:str="cpu",
               checkpoint_path:Path=checkpoints / "best_ensemble.pt",
               test_loader:DataLoader|None=None)->dict:
    """
    Context: This function analyzes the Ensemble model on the test data loader
    and returns 3 analytics data.
    1. The Correlation Data from Ensemble Variance and Absolute error
    2. MAE/RMSE error as Percentage and Actual Physical Unit by applying the scaling
    3. Calibration Data from the variance and actual absolute error
    Args:
        ensemble_size   =   number of the members in the ensemble. Default=10
        device          =   Here I am using CPU for processing so, leaving it as is.
        checkpoint_path =   Path to the checkpoint saved from training the ensemble
        test_loader     =   The test dataset on which this ensemble will be tested.
    """
    
    # checks
    if test_loader == None:
        return {
            "status":False,
            "content":None,
            "error":"Test Loader Not Provided"
        }
    
    
    # Evaluate ensemble on test set
    # - Spearman & Pearson Correlation (prediction vs abs error) per output
    # - MAE/RMSE Per output
    # - Calibration slope & intercept (binned scatter)   (calibration)
    
    # Necessary Info
    TARGET_COLS = [
        "max_stress_von_mises",
        "max_deformation",
        "mode_1_freq",
        "mode_2_freq",
        "mode_3_freq",
        "mode_4_freq",
    ]
    
    # Model loading from checkpoint
    ensemble = Ensemble(ensemble_size=ensemble_size).to(device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    for i, model in enumerate(ensemble.models):
        model.load_state_dict(checkpoint["model_state"][f"model_{i}"])
    
    # This ensemble is our model
    # Now we shall evaluate it on the test set
    # and get the 3 metrics from this model.
    # 1. The Pearson and Spearman correlation
    # 2. MAE/RMSE % error and Actual physical unit error
    # 3. Calibration slope & intercept (binned scatter)   (calibration)
    all_mean    =   []
    all_var     =   []
    all_true    =   []
    all_individual  =   []
    with torch.no_grad():
        ensemble.eval()
        for xb, yb in test_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            mean, var, individual = ensemble.predict_with_uncertainty(xb)
            all_mean.append(mean.cpu().numpy())
            all_var.append(var.cpu().numpy())
            all_true.append(yb.numpy())
            all_individual.append(individual.cpu().numpy())
        
        mean = np.vstack(all_mean)
        var  = np.vstack(all_var)
        true = np.vstack(all_true)
        individual =np.concatenate(all_individual, axis=1)
        
        """
        We will be considering abslute error correlation. Not error with sign.
        This is a crucial point in the analysis to be consistant about throughout 
        other experiments along with this one.
        """
        abs_error = np.abs(mean - true)
        # mean, var, true, abs_error, individual

    # -----------------------------------------------------------------------
    # Now we compute correlations                                           |
    # -----------------------------------------------------------------------
    """
    This experiment is with ensemble variance correlation with absolute errors.
    But ensembel variance is relatively correlated with the absolute error. Which
    depends on the limits of variance values to calibrate. So no same unit computation
    in either relative/normalized units or in Physical Units.
    """
    corr_results = []
    for i, name in enumerate(TARGET_COLS):
        v = var[:, i]           # this is the variance of the ensemble members
        e = abs_error[:, i]     # this is the absolute errors from ensemble prediction and actual error
        rho_s, p_s = spearmanr(v, e)
        rho_p, p_p = pearsonr(v, e)
        corr_results.append({
            "target":name,
            "spearman_rho":rho_s,
            "spearman_p":p_s,
            "pearson_rho":rho_p,
            "pearson_p":p_p
            })
    # -----------------------------------------------------------------------
    # This dataframe is the results                                         |
    # -----------------------------------------------------------------------
    results_df = pd.DataFrame(corr_results)

    
    # -----------------------------------------------------------------------
    # Now we compute the absolute erros as a Dataframe                      |
    # -----------------------------------------------------------------------    
    std_pred = np.sqrt(var)         # predicted standard deviation
    abs_error = np.abs(mean - true) # Actual absolute error
    
    n_bins = 10
    all_bin_data = {}
    summary_rows = []
    
    for i, name in enumerate(TARGET_COLS):
        s_pred = std_pred[:, i]
        e_act = abs_error[:, i]
        
        # Create bins based on predicted std using Quantiles for stability
        try:
            bin_indices = pd.qcut(s_pred, q=n_bins, labels=False, duplicates='drop')
        except ValueError:
            # Fallback if there are too many identical values
            bin_indices = pd.cut(s_pred, bins=n_bins, labels=False)
        
        unique_bins = np.unique(bin_indices[~np.isnan(bin_indices)])
        bin_data_list = []
        
        for b in range(n_bins):
            mask = bin_indices == b
            if np.sum(mask) > 0:
                avg_pred_std = np.mean(s_pred[mask])
                rmse_actual = np.sqrt(np.mean(e_act[mask]**2))
                count = np.sum(mask)
                bin_data_list.append({
                    "bin_id": b,
                    "avg_predicted_std": avg_pred_std,
                    "actual_rmse": rmse_actual,
                    "count": count
                })
        df_bins = pd.DataFrame(bin_data_list)
        all_bin_data[name] = df_bins
        
        
        # compute linear regression for summary metrics
        if len(df_bins) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                df_bins['avg_predicted_std'], 
                df_bins['actual_rmse']
            )
            mce = np.mean(np.abs(df_bins['avg_predicted_std'] - df_bins['actual_rmse']))
        else:
            slope, intercept, r_value, mce = 0, 0, 0, 0
            
        summary_rows.append({
            "target": name,
            "calibration_slope": slope,
            "calibration_intercept": intercept,
            "r_squared": r_value**2,
            "mean_calib_error": mce
        })
        
    summary_df = pd.DataFrame(summary_rows) # summary metrics
    
    # Calculate Global MAE and RMSE for the report
    global_mae = np.mean(abs_error, axis=0)
    global_rmse = np.sqrt(np.mean(abs_error**2, axis=0))
    
    # Create a dataframe for MAE/RMSE to match your other tables
    mae_rmse_rows = []
    for i, name in enumerate(TARGET_COLS):
        mae_rmse_rows.append({
            "target": name,
            "mae_normal": global_mae[i],
            "rmse_normal": global_rmse[i]
        })
    mae_rmse_df = pd.DataFrame(mae_rmse_rows)
    
    return {
        "success": True,
        "content": {
            "reference": "Ensemble Model Analysis",
            "correlation_data": results_df,
            "mae_rmse_data": mae_rmse_df,  # Proper table for global errors
            "calibration_bin_data": all_bin_data,
            "summary_metrics": summary_df,
        },
        "error": None,
    }

def report_generation(evaluation_results:dict|None=None)->dict:
    """
    This function is purely for reports generation in respective folders 
    so they can be accessed easily.
    Args:
        evaluation_results = this is the dict that evaluation function returns
        just give it here and all the report data would be generated as files.
    """
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    TARGET_COLS = [
            "max_stress_von_mises",
            "max_deformation",
            "mode_1_freq",
            "mode_2_freq",
            "mode_3_freq",
            "mode_4_freq",
        ]
    
    calibration = ""
    for names in TARGET_COLS:
        calibration += f"### {names}:\n{evaluation_results["content"]["calibration_bin_data"][names].to_markdown()}\n\n"

    report = f"""
# {evaluation_results["content"]["reference"]}

## Correlation Data

{evaluation_results["content"]["correlation_data"].to_markdown()}

## MAE/RMSE Actual

{evaluation_results["content"]["mae_rmse_data"].to_markdown()}

## Calibration Bin Data

{calibration}

## Summary Metrics

{evaluation_results["content"]["summary_metrics"].to_markdown()}
    """
    
    # Global reports direcotry. for the main project
    report_dir = PROJECT_ROOT / "reports"
    
    # Also save in the current test directory
    report_dir_local = results
    
    ensemble_report = "Ensemble-Variance-Error-Estimate.md"
    
    console.print(f"[x][dim]  Saving report in {report_dir}/{ensemble_report}[/]")
    console.print(f"[x][dim]  Saving report in {report_dir_local}/{ensemble_report}[/]")
    try:
        with open(report_dir/ensemble_report, 'w', encoding='utf-8') as f:
            f.write(report)
            
        with open(report_dir_local/ensemble_report, 'w', encoding='utf-8') as f:
            f.write(report)
        
        console.print(f"[x][dim]  Report saving successfull[/]")
    except Exception as e:
        console.print(f"[x][dim]  Report saving failed: ERROR {e}[/]")
            
    return {
        "success":True,
        "content":"Report Content",
        "error":None,
    }

if __name__=="__main__":
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    
    try:
        console.print("[x][dim]  Training Starting[/]")
        results_1 = train_ensemble()
        test_loader = results_1["content"]["test_loader"]
        
        # Now evaluation
        eval_result = evaluation(test_loader=test_loader)
        
        # now report generation
        report_gen = report_generation(evaluation_results=eval_result)
        
    except KeyboardInterrupt:
        console.print("[x][dim]  Inturrupted[/]")
    except Exception as e:
        console.print(f"[x][dim]  Training Failed: {e}")