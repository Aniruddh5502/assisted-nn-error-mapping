"""
In this file we shall create torch datalaoders.

Dataset Division
train   50%
error   30%
val     10%
test    10%
"""
import torch, json
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from pandas import DataFrame
from pathlib import Path

# printing
from rich.console import Console
from rich.markdown import Markdown

# local
from gaussian_process.utils.paths import DATASET_MAIN, DATA_DIR

class DataLoaderGP():
    def __init__(self, 
                 dataset_main:Path=DATASET_MAIN,
                 # the rest is computed as test ratio
                 train_error_val_test:list[float]=[50, 30, 10, 10],
                 data_dir:Path=DATA_DIR,
                 console:Console=Console(),
                 ):
        self.dataset_main               =   dataset_main
        self.train_error_val_ratio      =   train_error_val_test
        self.data_dir                   =   data_dir
        self.console                    =   console
        
        # data files
        self.scale_file         =   data_dir / "scale.json"
        self.train_file         =   data_dir / "train.csv"
        self.error_file         =   data_dir / "error.csv"
        self.test_file          =   data_dir / "test.csv"
        self.valid_file         =   data_dir / "valid.csv"
        self.input_cols         =   ["beam_width", "beam_length", "fillet_radius", "beam_height"]
        self.target_cols        =   ["max_stress_von_mises", "max_deformation", "mode_1_freq", "mode_2_freq", "mode_3_freq", "mode_4_freq",]
        self.cols               =   self.input_cols + self.target_cols
        
    def clean_and_scale_data(self):
        # loading the data
        self.raw_data = pd.read_csv(self.dataset_main, encoding='utf-8')
        
        # selecting sepecific columns
        self.raw_data = self.raw_data[self.cols]
        
        # replacing empty values with NaN
        self.raw_data = self.raw_data.replace("",np.nan).dropna()
        self.columns = list(self.raw_data.columns)
        self.dataframe = self.raw_data
        
        # now we scale the dataframe
        self.scale_dict = {}
        self.scaled_dataframe = self.dataframe.copy()
        for col in self.cols:
            vmin = self.scaled_dataframe[col].min()
            vmax = self.scaled_dataframe[col].max()
            self.scale_dict[col] = {"min":float(vmin), "max":float(vmax)}
            
            # now we scale the data
            if vmax>vmin:
                self.scaled_dataframe[col] = (self.dataframe[col] - vmin)/(vmax-vmin)
            else:
                self.scaled_dataframe[col] = 0.0
    
        return self.scaled_dataframe, self.scale_dict
    
    
    def split_dataset(self) -> dict[str, DataFrame]:
        """
        This function will split the dataset and create
        dataloader from each dataset percent
        """
        np.random.seed(seed=41)  # fixed random seed for reproducability
        n   = len(self.dataframe)
        idx = np.random.permutation(n)

        # convert percentages -> fractions (works for both [50,30,10,10] and [0.5,0.3,0.1,0.1])
        total  = sum(self.train_error_val_ratio)
        ratios = [r / total for r in self.train_error_val_ratio]

        n_error = int(n * ratios[1])
        n_val   = int(n * ratios[2])
        n_test  = int(n * ratios[3])
        n_train = n - n_error - n_val - n_test   # remainder goes to train so counts sum to n

        train_idx = idx[:n_train]
        error_idx = idx[n_train : n_train + n_error]
        val_idx   = idx[n_train + n_error : n_train + n_error + n_val]
        test_idx  = idx[n_train + n_error + n_val : n_train + n_error + n_val + n_test]

        # let's save the datasets in data/ folder
        self.scaled_dataframe.iloc[train_idx].reset_index(drop=True).to_csv(self.train_file, index=False)
        self.scaled_dataframe.iloc[error_idx].reset_index(drop=True).to_csv(self.error_file, index=False)
        self.scaled_dataframe.iloc[val_idx].reset_index(drop=True).to_csv(self.valid_file, index=False)
        self.scaled_dataframe.iloc[test_idx].reset_index(drop=True).to_csv(self.test_file, index=False)

        # saving the scale.json
        with open(self.scale_file, 'w', encoding='utf-8') as file:
            json.dump(self.scale_dict, file, indent=4)

        datasets = {
            "train": self.scaled_dataframe.iloc[train_idx].reset_index(drop=True),
            "error": self.scaled_dataframe.iloc[error_idx].reset_index(drop=True),
            "val":   self.scaled_dataframe.iloc[val_idx].reset_index(drop=True),
            "test":  self.scaled_dataframe.iloc[test_idx].reset_index(drop=True),
        }
        return datasets


    def dataset_to_dataloader(self, 
                              datasets:dict[str, DataFrame],
                              device:str="cpu",
                              batch_size:int=32)->dict[str, DataLoader]:
        """
        This function takes the dict of pandas dataframes and then returns
        the torch DataLoaders
        """
        train_dataset   =   datasets.get("train")
        error_dataset   =   datasets.get("error")
        val_dataset     =   datasets.get("val")
        test_dataset    =   datasets.get("test")
        
        # now first we convert them to numpy arrays
        train_src_tensor    =   torch.tensor(train_dataset[self.input_cols].values, dtype=torch.float32, device=device)
        train_target_tensor =   torch.tensor(train_dataset[self.target_cols].values, dtype=torch.float32, device=device)
        
        error_src_tensor    =   torch.tensor(error_dataset[self.input_cols].values, dtype=torch.float32, device=device)
        error_target_tensor =   torch.tensor(error_dataset[self.target_cols].values, dtype=torch.float32, device=device)
        
        val_src_tensor      =   torch.tensor(val_dataset[self.input_cols].values, dtype=torch.float32, device=device)
        val_target_tensor   =   torch.tensor(val_dataset[self.target_cols].values, dtype=torch.float32, device=device)
        
        test_src_tensor     =   torch.tensor(test_dataset[self.input_cols].values, dtype=torch.float32, device=device)
        test_target_tensor  =   torch.tensor(test_dataset[self.target_cols].values, dtype=torch.float32, device=device)
        
        # now creating dataset
        train_ds            =   TensorDataset(train_src_tensor, train_target_tensor)
        error_ds            =   TensorDataset(error_src_tensor, error_target_tensor)
        val_ds              =   TensorDataset(val_src_tensor, val_target_tensor)
        test_ds             =   TensorDataset(test_src_tensor, test_target_tensor)
        
        
        # now creating dataloader
        train_dataloader    =   DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        error_dataloader    =   DataLoader(error_ds, batch_size=batch_size, shuffle=False)
        val_dataloader      =   DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
        test_dataloader     =   DataLoader(test_ds,  batch_size=batch_size, shuffle=False)
        
        return {
            "train":train_dataloader,
            "error":error_dataloader,
            "val":val_dataloader,
            "test":test_dataloader,
        }
    
    def get_datasets_loaders(self)->DataLoader:
        """
        This is the main function that sends back the data
        loaders that can be used for training and other stuffs
        """
        
        # clean and scale data
        self.scaled_dataframe, self.scale_dict = self.clean_and_scale_data()

        # now we split the data
        datasets = self.split_dataset()
        
        # now we shall create dataloader from the datasets
        dataloaders = self.dataset_to_dataloader(datasets=datasets)

        return dataloaders

        
if __name__=="__main__":
    data_loader_gp = DataLoaderGP()
    data_loader_gp.get_datasets_loaders()
        