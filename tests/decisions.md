---
Title: Error Aware Surrogate Design for Compliant Mechanism Synthesis
Descriptions: This file shall record the performance and other metrics of error prediction for these 3 seperate test cases.
---
# Baselines
These are the things you would want to report for each

1. Pearson/Spearman(Ranking)
2. MAE/RMSE(Predicted Error - Actual Error) Normalized Value + Physical Unit Value
3. Calibration slope & intercept (binned scatter)   (calibration)

## Ensemble Variance [done]
## Assisted Neural Net [done]
## Conformal prediction [not done]
## GP / Kriging surrogate [done]

## Head-to-Head: GP vs Assisted NN vs Ensemble (shared test set, 190 rows)

Spearman (predicted vs actual error):

| target | GP | Assisted NN | Ensemble |
|---|---|---|---|
| max_stress_von_mises | 0.937 | 0.560 | 0.427 |
| max_deformation | 0.951 | 0.669 | 0.514 |
| mode_1_freq | 0.962 | 0.518 | 0.355 |
| mode_2_freq | 0.958 | 0.562 | 0.270 |
| mode_3_freq | 0.893 | 0.305 | 0.449 |
| mode_4_freq | 0.928 | 0.523 | 0.200 |

MAE / RMSE (predicted vs actual error, normalized units):

| target | GP MAE | NN MAE | GP RMSE | NN RMSE |
|---|---|---|---|---|
| max_stress_von_mises | 0.0083 | 0.0325 | 0.0135 | 0.0589 |
| max_deformation | 0.0066 | 0.0272 | 0.0093 | 0.0621 |
| mode_1_freq | 0.0059 | 0.0247 | 0.0080 | 0.0417 |
| mode_2_freq | 0.0058 | 0.0230 | 0.0074 | 0.0301 |
| mode_3_freq | 0.0067 | 0.0222 | 0.0091 | 0.0349 |
| mode_4_freq | 0.0066 | 0.0204 | 0.0086 | 0.0293 |

Conclusion: GP is the clear winner on correlation (Spearman 0.89-0.96 vs
0.30-0.67) and on error-magnitude accuracy (MAE 0.006-0.008, 3-4x lower
than assisted_nn and roughly matching ensemble's best). The error field is
smooth, so the exact GP interpolates it almost perfectly. assisted_nn does
not win any metric against GP, but remains the simplest of the learning
approaches and the clear simplicity choice versus ensemble (5 models to
train/store) or a GP needing MLL-convergence training (~80 s, O(N^3)
inference scaling).

Calibration caveat: GP calibration slopes are 0.005-0.09 (not ~1) because
the bins on predicted error are nearly flat in actual RMSE - the GP explains
the error field so well that residual magnitudes are small and almost
constant across bins. Assisted NN slopes were 0.42-1.12. Slope ~1 is a
target when predicted error magnitude matches actual magnitude; a very
accurate model with small residuals produces low slopes instead. Read
calibration together with MAE/RMSE and correlation, not in isolation.

## Notes
The assisted neural network experiment is now complete. Results are recorded in reports/assisted_nn_report.md and tests/assisted_nn/results/analytics.md. We are moving forward with the next experiment.

The GP experiment is complete (2026-12-20). Results in reports/gp_report.md and tests/gaussian_process/results/gp_report.md (identical copies). Key lessons:
1. The GP needs full MLL-convergence training (full-batch Adam lr 0.1, 500 epochs, ~80 s). Reusing assisted_nn's 40-step MLP budget leaves hyperparameters at gpytorch init (noise ~0.3, outputscale ~0.3-0.4) - the model underfits badly and Spearman drops to 0.20-0.64. MLP step budgets do not transfer to GP hyperparameter fitting.
2. The error field E = |P - A| is smooth in the 4-D feature space, so an exact GP with ARD kernel interpolates it: 5-fold CV Spearman 0.898-0.944 on the training pool confirms this is genuine generalization, not leakage (test rows verified disjoint from all training data).
3. Both experiments use byte-identical primary.pt (SHA256 9AAA60B0...), identical frozen splits from assisted_nn, and the same 3-metric evaluation math, so the head-to-head is fair.
4. assisted_nn is retained as the simplicity baseline: one primary + one error mapper, no MLL tuning, no O(N^3) inference cost, trivially batched. GP is the accuracy choice.

TIME_STAMP: 2026-12-20 22:50:53
