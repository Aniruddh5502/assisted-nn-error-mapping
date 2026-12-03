---
Title: Ensemble Neural Network Architecture Test
Description: In this test I test if ensembles member response variacne can be a good predictor of Absolute Error of the Ensemble Model. Primaryly by testing the correlations, MAE, RMSE and calibration data. Ignoring the division of false positive, false negative, true positive and true negative analysis.
Draft: false
---

# Ensemble Neural Network Architecture Test
Vanilla Neural network in ensemble formation is used here to test. No complextities or extra cleverness in architectural granilarity is added to purely test the basic architecture.

## Status
Done. Results are stored in tests/ensemble_test/results/ folder and also in the results/ folder.

## Usage
To run the full experiment with one command that compltes data cleaning, model training, analytics and report generation-Run this command.

```bash
cd tests
python -m ensemble_test.src.main
```

## Results
- results/Ensemble-Variance-Error-Estimate.md - Full report containing correlation data, MAE/RMSE tables, calibration bin data, and summary metrics.
- Correlation coefficients (Pearson & Spearman) per target.
- Calibration plots showing the relationship between predicted ensemble spread and actual prediction error.