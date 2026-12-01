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


from assisted_nn.core.models import Primary, ErrorMapper
from assisted_nn.utils.config import data_folder, accent, success, another, focus
from assisted_nn.utils.analysis import (get_test_dl,
                                        get_actual_error_df,
                                        get_predicted_error_df)


# report folder
project_root = Path(__file__).resolve().parents[3]
report_dir   = project_root / "reports"

# Make them if not present
report_dir.mkdir(exist_ok=True, parents=True)



def correlation_analysis(true_error:pd.DataFrame, 
                         pred_error:pd.DataFrame,
                         report_dir:Path)->dict:
    """
    This function takes two error df prediction and comp
    """
    target_columns = []
    report = """
# Assisted Neural Network Correlation Report
This is pearson and spearman correlation between the predicted and actual errors produced by the Primary Model. And Predicted by the Error Mapper model.

| Target Name | Spearman | Pearson |
|-------------|----------|---------|"""

    for column in true_error.columns:
        target_columns.append(column)
        pearson_correlation = true_error[f'{(column)}'].corr(pred_error[f"{column}"], method="pearson")
        spearman_correlation= true_error[f"{column}"].corr(pred_error[f"{column}"], method="spearman")
        report += f"\n|{column} | {spearman_correlation:.4f} | {pearson_correlation:.4f} | "
    
    # printing the report into terminal
    console.print("\n\n")
    console.print(Markdown(report))
    
    # storing the report
    try:
        report_path = report_dir / "correlation-report.md"
        with open(report_path, 'w', encoding='utf-8') as file:
            file.write(report)    
    except Exception as e:
        console.print(f"[{accent}]ERROR: [/]{e}")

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
    # =====================================================================
    # Creating test dataloader
    # =====================================================================
    try:
        dataloader = get_test_dl(test_dataset_path=data_folder/"test.csv")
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
    
    return {
        "success":True,
        "content":"Stub",
        "error":None,
    }

if __name__=="__main__":
    from rich.console import Console
    from rich.markdown import Markdown
    console = Console()
    
    # Test Dataloader
    dataloader = get_test_dl(test_dataset_path=data_folder/"test_df.csv")
    if isinstance(dataloader["content"], DataLoader):
        console.print(f"[{accent}]Test 1:[/]    [{success}]Dataloader function test succesfull[/]")
    else:
        console.print(f"[{accent}]Test 1:[/]    [{focus}] Dataloader function test failed[/]")
    
    # getting error predictions
    actual_error_df = get_actual_error_df(dataloader["content"])
    if isinstance(actual_error_df, pd.DataFrame):
        console.print(f"[{accent}]Test 2:[/]    [{success}]Primary Model prediction test succesfull[/]")
    else:
        console.print(f"[{accent}]Test 2:[/]    [{focus}]Primary Model prediction failed")
    print(actual_error_df.describe())
    
    # predicting errors with error mapper
    pred_error_df = get_predicted_error_df(dataloader["content"])
    if isinstance(pred_error_df, pd.DataFrame):
        console.print(f"[{accent}]Test 3:[/]    [{success}]Error Mapper models prediction succesfull")
    else:
        console.print(f"[{accent}]Test 3:[/]    [{focus}]Error Mapper model prediction failed.")
        
    # now the correlation analysis
    correlation_result = correlation_analysis(actual_error_df, pred_error_df, report_dir=report_dir)
    