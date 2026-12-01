---
title: Assisted neural network architecture test
description: In this test I use an additional vanilla neural network to try to map the error landscape of the primary Surrogate model. If the error fields of the outputs are a function of the input, then this NN should be able to learn the manifold given the model has enough capacity.
draft: false
---
# Assisted Neural Networks: Input Driven Error Estimation


## Usage

### 1. Prepare the Data
Ensure you are in the project root or the `tests` directory.
```bash
python -m assisted_nn.utils.data_loader
```

### 2. Train the Primary Model
```bash
python -m assisted_nn.core.train
```

### 3. Train the Error Mapper Model
```bash
python -m assisted_nn.core.trainer_errormapper
```

### 4. Run Correlation Analysis
To execute the final validation and generate the correlation report:
```bash
python -m assisted_nn.src.main
```

## Results & Reporting
After running the experiment, a detailed report is generated at:
`reports/correlation-report.md`

The report contains Pearson and Spearman correlation coefficients for each target variable, indicating the reliability of the error estimation.

# Result Reporting
1. Correlation between predicted error and actual absolute error
2. MAE + RMSE both in normalized value as ensemble test doesn't have physical unit compariosn.
3. Calibration curve.