# global imports
import torch
import pandas as pd
import numpy as np
from rich.console import Console
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

console = Console()

# local imports
from assisted_nn.utils.config import data_folder, model_folder
from assisted_nn.core.models import Primary, ErrorMapper

# -------------------------------------------------------------------
# Paths                                                             |
# -------------------------------------------------------------------
primary_model_weights_path = model_folder / "primary.pt"
error_mapper_model_weights_path = model_folder / "error_mapper.pt"


def get_test_dl(test_dataset_path:Path=data_folder / "test_df.csv")->DataLoader|dict:
    """
    This function creates test dataloaders for analytics.
    Args:
        test_dataset_path = Path to the test csv
    """
    # input validation
    if test_dataset_path.suffix != ".csv":
        return {
            "success":False,
            "content":None,
            "error":"Dataset path provided is not a .csv file",
        }
    try:
        # Now we make dataloader from the csv(no shuffling as we want to keep them deterministic)
        test_df = pd.read_csv(test_dataset_path)
        features = ['beam_width', 'beam_length', 'fillet_radius', 'beam_height']
        targets = ['max_stress_von_mises', 'max_deformation', 'mode_1_freq', 'mode_2_freq', 'mode_3_freq', 'mode_4_freq']
        
        # creating tensors
        feature_t = torch.tensor(test_df[features].values, dtype=torch.float32)
        target_t  = torch.tensor(test_df[targets].values,  dtype=torch.float32)
        
        # Tensor Dataset
        test_ds   = TensorDataset(feature_t, target_t)
        # dataloader
        test_dl   = DataLoader(test_ds, batch_size=32, shuffle=False)
        
        return {
            "success":True,
            "content":test_dl,
            "error":None,
        }
    except Exception as e:
        console.print(f"Error Occured: {e}")
        return {
            "success":False,
            "content":"Test dataloader creation has failed",
            "error":e
        }

def get_actual_error_df(test_dataloders:DataLoader, 
                        primary_model_path:Path=primary_model_weights_path)->pd.Dataframe:
    """
    Here we shall first load the primary model and 
    then use the test_dataloaders to predict the target columns
    then use the actual target columns to
    """
    # load the primary model first.
    device = torch.device('cpu')
    try:
        model = Primary()
        model.load_state_dict(torch.load(primary_model_path, map_location=device))
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Model loading failed. ERROR: {e}")
        return {
            "success":False,
            "content":None,
            "error":e
        }
    
    try:
        targets = ['max_stress_von_mises', 'max_deformation', 'mode_1_freq', 'mode_2_freq', 'mode_3_freq', 'mode_4_freq']

        predictions = []
        y_true_all  = []
        # with no grad, run prediction
        with torch.no_grad():
            for x_batches, y_batches in test_dataloders:
                x_batches = x_batches.to(device)
                y_batches = y_batches.to(device)
                predictions.append(model(x_batches).cpu().numpy())
                y_true_all.append(y_batches.cpu().numpy())
        
        preds = np.concatenate(predictions, axis=0)
        y_true = np.concatenate(y_true_all, axis=0)
        abs_error = np.abs(y_true-preds)
        abs_error_df = pd.DataFrame(abs_error, columns=[f"{t}_error" for t in targets])
                    
        return {
            "success":True,
            "content":abs_error_df,
            "error":None
            }
    except Exception as e:
        return {
            "success":False,
            "content":None,
            "error":e
        }

def get_predicted_error_df(test_dataloaders:DataLoader,
                           error_mapper_model_path:Path=error_mapper_model_weights_path):
    """
    Here we shall use the ErrorMapper class model to predict
    the error contents for the target columns from the input 
    columns. And then return them as df.
    
    Args:
        test_dataloaders: DataLoader created from test.csv
        error_mapper_model_path: Secondary models weight path
    """
    try:
        # input validation
        if not isinstance(test_dataloaders, DataLoader):
            return {
                "success":False,
                "content":None,
                "error":"Provided dataloader is not valid",
            }
        
        # After input validation we take the feature, targets
        # pass them through the error mapper get the errors df
        device = torch.device('cpu')
        model = ErrorMapper()
        model.load_state_dict(torch.load(error_mapper_model_path, map_location=device))
        model.to(device)
        model.eval()
        
        targets = ['max_stress_von_mises', 'max_deformation', 'mode_1_freq', 'mode_2_freq', 'mode_3_freq', 'mode_4_freq']
        
        predictions, y_true = [],[]
        with torch.no_grad():
            for x_batch, y_batch in test_dataloaders:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                predictions.append(model(x_batch).cpu().numpy())
                y_true.append(y_batch.cpu().numpy())
        pred = np.concatenate(predictions, axis=0)
        y_true_all = np.concatenate(y_true, axis=0)
        pred_df = pd.DataFrame(pred, columns=[f"{t}_error" for t in targets])
        return {
            "success":True,
            "content":pred_df,
            "error":None
            }
    except Exception as e:
        return {
            "success":False,
            "content":None,
            "error":e
        }