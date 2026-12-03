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

from assisted_nn.core.models import Primary, ErrorMapper
from assisted_nn.utils.config import data_folder, results_folder, accent, success, another, focus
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
    actual error and predicted error in normalized form"""
    
    return {
        "success":True,
        "content":"stub",
    }

def calibration_metrics()->dict:
    """This function computes the calibration metrics and
    returns a dataframe of all those"""
    return {
        "success":True,
        "content":"stub"
    }
    
    
def main():
    """
    This function shall run all 3 metrics calculations
    1. Correlation Analysis
    2. MAE, RMSE computation
    3. Calibration Data.
    """
    # This variable shall hold 3 analysis variables.
    full_report = ""
    
    try:
        # =====================================================================
        # Creating test dataloader
        # =====================================================================
        try:
            dataloader = get_test_dl(test_dataset_path=data_folder/"test_df.csv")
            if dataloader["success"]==True:
                test_dl = dataloader['content']
            else:
                console.print(f"Error Occured while creating dataloader: {e}")
        except Exception as e:
            console.print(f"Error occured while creating dataloader: {e}")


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
        
        
        # =====================================================================
        # Correlation Analysis
        # =====================================================================
        correlation = correlation_analysis(true_error=actual_error_df,
                                        pred_error=predicted_error_df)
        if correlation["success"]==True:
            # now get the correlation data
            correlation_df = correlation["content"]
            
            # let's see and print it
            console.print(f"\n\n# Assisted Neural Network methods error prediction correlation\n")
            console.print(correlation_df.to_markdown())
            # saving correlation analysis
            with open(results_folder/"correlation_result.md", 'w', encoding='utf-8') as f:
                f.write(correlation_df.to_markdown())
        else:
            console.print(f"Correlation Analysis Failed")
        
        
        # =====================================================================
        # RMSE, MAE calculation
        # =====================================================================
        # Here we compute the difference between the predicted
        # and actual error per row. (actual-predict)/(actual)*100 %
        # and for RMSE its sqrt(np.mean((actual-predict)**2))
        error_np    =   np.abs(actual_error_df.to_numpy() - predicted_error_df.to_numpy())
        mae         =   error_np / actual_error_df.to_numpy() * 100
        rmse        =   np.sqrt(np.mean((error_np)**2))
        # IDK man this look correct
        
        return {
            "success":True,
            "content":"Stub",
            "error":None,
        }

    except Exception as e:
        console.print(f"Error Occured: {e}")
        {
            "success":False,
            "error":e
        }

if __name__=="__main__":
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    
    main()