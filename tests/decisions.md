---
Title: Error Aware Surrogate Design for Compliant Mechanism Synthesis
Descriptions: Decisions taken from head-to-head results of Assisted NN, Ensemble Variance, and GP error surrogates. Used as the basis for the paper.
---

# Baselines (fixed judging metrics)
Every experiment is judged on exactly three metrics:
1. Correlation (Spearman + Pearson of predicted vs actual error) — unit-agnostic, comparable across models
2. MAE/RMSE (predicted error vs actual error) — unit-specific, NOT comparable across models; within-model diagnostic only
3. Calibration (10-bin binned scatter, slope/intercept/R2) — unit-agnostic shape check

## Cross-model head-to-head basis
The goal of an error surrogate is to indicate a high-error point from a low-error point. That is a ranking task, so correlation is the primary cross-model metric. MAE/RMSE are in the model's own output units and cannot be compared head-to-head (Assisted NN, Ensemble, and GP each predict error in different scales). Use MAE/RMSE only to sanity-check a single model's absolute error level, never to rank models against each other.

## Head-to-Head results (shared test set, assisted_nn test_df.csv)

### Correlation (predicted vs actual error) — PRIMARY cross-model metric

| target | GP Spearman | GP Pearson | Assisted NN Spearman | Assisted NN Pearson | Ensemble Spearman | Ensemble Pearson |
|---|---|---|---|---|---|---|
| max_stress_von_mises | 0.937 | 0.983 | 0.932 | 0.975 | 0.427 | 0.562 |
| max_deformation | 0.951 | 0.992 | 0.977 | 0.987 | 0.514 | 0.586 |
| mode_1_freq | 0.962 | 0.988 | 0.889 | 0.967 | 0.355 | 0.478 |
| mode_2_freq | 0.958 | 0.986 | 0.931 | 0.973 | 0.270 | 0.361 |
| mode_3_freq | 0.893 | 0.977 | 0.800 | 0.956 | 0.449 | 0.439 |
| mode_4_freq | 0.928 | 0.973 | 0.874 | 0.948 | 0.200 | 0.275 |

### Calibration (10-bin binned scatter) — SECONDARY cross-model metric

| target | GP slope | GP R² | Assisted NN slope | Assisted NN R² | Ensemble slope | Ensemble R² |
|---|---|---|---|---|---|---|
| max_stress_von_mises | 0.088 | 0.766 | 0.125 | 0.642 | 2.929 | 0.813 |
| max_deformation | 0.049 | 0.652 | 0.143 | 0.886 | 1.950 | 0.865 |
| mode_1_freq | 0.014 | 0.121 | 0.047 | 0.224 | 1.541 | 0.890 |
| mode_2_freq | 0.005 | 0.019 | 0.022 | 0.316 | 1.258 | 0.822 |
| mode_3_freq | 0.019 | 0.253 | -0.000 | 0.000 | 1.097 | 0.943 |
| mode_4_freq | 0.024 | 0.223 | 0.076 | 0.551 | 0.790 | 0.767 |

### MAE/RMSE (within-model diagnostics only — NOT cross-model comparable)

| target | GP MAE | GP RMSE | Assisted NN MAE | Assisted NN RMSE | Ensemble MAE | Ensemble RMSE |
|---|---|---|---|---|---|---|
| max_stress_von_mises | 0.00826 | 0.01347 | 0.00966 | 0.01667 | 0.00849 | 0.01996 |
| max_deformation | 0.00659 | 0.00929 | 0.00705 | 0.01285 | 0.00364 | 0.01097 |
| mode_1_freq | 0.00595 | 0.00797 | 0.01007 | 0.01418 | 0.00376 | 0.00640 |
| mode_2_freq | 0.00577 | 0.00741 | 0.00841 | 0.01054 | 0.00349 | 0.00567 |
| mode_3_freq | 0.00673 | 0.00909 | 0.00949 | 0.01256 | 0.00425 | 0.00631 |
| mode_4_freq | 0.00656 | 0.00861 | 0.00923 | 0.01269 | 0.00541 | 0.00758 |

# Decisions for the paper

## D1. GP is the accuracy winner for error-field ranking
GP achieves the highest Spearman correlation on all six targets (0.893-0.962) and Pearson 0.973-0.992. It best separates high-error points from low-error points. The error field E = \|P - A\| is smooth in the 4-D feature space, so an exact GP with ARD kernel interpolates it almost perfectly. 5-fold CV (Spearman 0.898-0.944) confirms genuine generalization, not leakage (test rows verified disjoint from all training data).

## D2. Ensemble is best calibrated for uncertainty magnitude, weakest at ranking
Ensemble calibration slopes are nearest to 1 (0.79-2.93) with high R² (0.77-0.94), meaning its predicted uncertainty magnitude tracks actual error magnitude across bins. However, its Spearman (0.20-0.51) and Pearson (0.27-0.59) are far below GP and assisted NN. It knows "how much error on average" but not "which samples will have high error."

## D3. Assisted NN is the simplicity baseline, not the accuracy winner
Assisted NN has strong correlation (Spearman 0.800-0.977, Pearson 0.948-0.987) but flat calibration (slopes -0.000 to 0.143, R² 0.000-0.886). It is retained as the simplest learning approach: one primary NN + one error mapper, no MLL tuning, no O(N³) inference scaling, trivially batched. Use when inference speed and deployment simplicity matter more than peak error-prediction accuracy.

## D4. Calibration must be read jointly with correlation
GP calibration slopes are 0.005-0.09, far from 1. This is NOT miscalibration: it is a consequence of accuracy. Because GP predicts the error field so well, residual magnitudes are small and nearly constant across bins, producing flat slopes and low R². A slope ~1 with high MAE means matched magnitude but wrong per-point; low slope + low MAE means accurate per-point predictions. Always report calibration together with correlation, never in isolation.

## D5. MAE/RMSE are not cross-model decision criteria
Assisted NN, Ensemble, and GP predict uncertainty in different units/scales. MAE/RMSE values in the table above are within-model diagnostics only. Do not use them to claim one model is more accurate than another. Cross-model comparison rests on correlation and calibration only.

## D6. Experimental fairness protocol (known caveat)
- Assisted NN and GP reuse the byte-identical primary.pt for the forward pass (SHA256 verified). Ensemble trains its own 5 primary models from scratch on the same training data, so its base predictions may differ from Assisted NN/GP.
- Identical frozen test set from assisted_nn splits (test_df.csv, 190 rows).
- GP trains on assisted_nn error_mapper_training.csv (+ val.csv); evaluates on assisted_nn test_df.csv.
- Same 3-metric evaluation math across all three methods.
- GP training: full-batch Adam lr 0.1, 500 epochs (~80 s). MLP step budgets do not transfer to GP MLL fitting.
- Fairness implication: GP vs Assisted NN is a clean head-to-head (identical primary). Ensemble vs the others shares the test set and training data but not the identical primary weights, so Ensemble's correlation advantage/disadvantage partly reflects different base predictions, not just the error method.

TIME_STAMP: 2026-12-20
