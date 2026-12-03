---
title: Assisted neural network architecture test
description: In this test I use an additional vanilla neural network to try to map the error landscape of the primary Surrogate model. If the error fields of the outputs are a function of the input, then this NN should be able to learn the manifold given the model has enough capacity.
draft: false
---
# Assisted Neural Networks: Input Driven Error Estimation
In this experiment we test if Assisted Neural Netowrk architecture can produce superior results compared to the other model architectures/methods to predict absolute error. We shall track 3 metrics to track this performance.

- Correlation between predicted error and actual error in both spearman and pearson.
- MAE and RMSE on the both predicted and actual absolute error.
- Calibration analytics from the prediction system.

## Status
This experiment is done. Results are recorded in reports/assisted_nn_report.md and tests/assisted_nn/results/analytics.md. We are moving forward with the next experiment.

## Usage

### 1. Prepare the Data
Ensure you are in the project root or the tests directory.
python -m assisted_nn.utils.data_loader

### 2. Train the Primary Model
python -m assisted_nn.core.train

### 3. Train the Error Mapper Model
python -m assisted_nn.core.trainer_errormapper

### 4. Run Correlation Analysis
To execute the final validation and generate the correlation report:
python -m assisted_nn.src.main

## Results & Reporting
After running the experiment, a detailed report is generated at:
reports/assisted_nn_report.md

The report contains Pearson and Spearman correlation coefficients for each target variable, indicating the reliability of the error estimation.

# Result Reporting
1. Correlation between predicted error and actual absolute error
2. MAE + RMSE both in normalized value as ensemble test doesn't have physical unit comparison.
3. Calibration curve.

## Notes
The assisted neural network experiment is complete. The primary model and the error mapper model are both trained and evaluated. The three metrics required for judging an experiment, correlation data, MAE and RMSE data, and calibration data, are all reported in reports/assisted_nn_report.md and tests/assisted_nn/results/analytics.md.

TIME_STAMP: 2026-12-03 23:35:04