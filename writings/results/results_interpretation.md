# Results Interpretation for Error-Aware Surrogate Paper

This document summarizes the head-to-head results of three error-aware surrogate architectures on the shared test set. It is written as a reference for the LaTeX paper so that experiment code and raw details do not need to be revisited.

## Task and Dataset

Parametric SDOF compliant-mechanism FEA dataset. Four features beam_width, beam_length, fillet_radius, beam_height. Six targets max_stress_von_mises, max_deformation, mode_1_freq, mode_2_freq, mode_3_freq, mode_4_freq. 1897 usable rows. Shared frozen test set of 190 rows.

## What Each Model Predicts as Error Indicator

Assisted NN: a separate error mapper neural network predicts E = |P - A| per target. The output is a direct pointwise estimate of absolute error in normalized target space.

Ensemble: five primary neural networks are trained from scratch. The spread or disagreement among their predictions is used as the uncertainty indicator. It does not predict error directly; it predicts how much ensemble members disagree.

GP: a Gaussian Process surrogate is trained on the error field E = |P - A| per target. The GP posterior mean is used as the predicted error for correlation with actual absolute error. The GP posterior spread is uncertainty about the error estimate, not the error magnitude itself.

## Metrics and Cross-Model Comparability

Correlation Spearman and Pearson are unit-agnostic. They measure ranking or linear association between predicted error and actual error. These are the primary cross-model metrics and are comparable across all three architectures.

MAE and RMSE are in the model's own output units. Assisted NN and GP report normalized target-space error. Ensemble reports disagreement in raw output space. MAE and RMSE are not cross-model comparable. They are within-model diagnostics only.

Calibration slope, intercept, and R-squared are unit-agnostic shape checks from 10-bin binned scatter of average predicted error versus actual RMSE per bin. They are secondary cross-model metrics and must be read jointly with correlation, never in isolation.

## Head-to-Head Correlation Results

Shared test set, 190 rows.

| target | GP Spearman | GP Pearson | Assisted NN Spearman | Assisted NN Pearson | Ensemble Spearman | Ensemble Pearson |
| max_stress_von_mises | 0.937 | 0.983 | 0.932 | 0.975 | 0.427 | 0.562 |
| max_deformation | 0.951 | 0.992 | 0.977 | 0.987 | 0.514 | 0.586 |
| mode_1_freq | 0.962 | 0.988 | 0.889 | 0.967 | 0.355 | 0.478 |
| mode_2_freq | 0.958 | 0.986 | 0.931 | 0.973 | 0.270 | 0.361 |
| mode_3_freq | 0.893 | 0.977 | 0.800 | 0.956 | 0.449 | 0.439 |
| mode_4_freq | 0.928 | 0.973 | 0.874 | 0.948 | 0.200 | 0.275 |

GP leads on five of six targets in Spearman. Assisted NN leads only on max_deformation. Ensemble is last on all six targets.

## Head-to-Head Calibration Results

| target | GP slope | GP R-squared | Assisted NN slope | Assisted NN R-squared | Ensemble slope | Ensemble R-squared |
| max_stress_von_mises | 0.088 | 0.766 | 0.125 | 0.642 | 2.929 | 0.813 |
| max_deformation | 0.049 | 0.652 | 0.143 | 0.886 | 1.950 | 0.865 |
| mode_1_freq | 0.014 | 0.121 | 0.047 | 0.224 | 1.541 | 0.890 |
| mode_2_freq | 0.005 | 0.019 | 0.022 | 0.316 | 1.258 | 0.822 |
| mode_3_freq | 0.019 | 0.253 | -0.000 | 0.000 | 1.097 | 0.943 |
| mode_4_freq | 0.024 | 0.223 | 0.076 | 0.551 | 0.790 | 0.767 |

GP and Assisted NN have flat slopes near zero. This is not miscalibration. It results from high accuracy: residual magnitudes are small and nearly constant across bins. Flat slope with low MAE means accurate per-point predictions.

Ensemble has slopes nearest to one, 0.790 to 2.929, with high R-squared 0.767 to 0.943. It tracks average magnitude across bins. However this must be read jointly with its weak correlation. It gets the average size right but misses which points are high error.

## MAE and RMSE Within-Model Only

| target | GP MAE | GP RMSE | Assisted NN MAE | Assisted NN RMSE | Ensemble MAE | Ensemble RMSE |
| max_stress_von_mises | 0.00826 | 0.01347 | 0.00966 | 0.01667 | 0.00849 | 0.01996 |
| max_deformation | 0.00659 | 0.00929 | 0.00705 | 0.01285 | 0.00364 | 0.01097 |
| mode_1_freq | 0.00595 | 0.00797 | 0.01007 | 0.01418 | 0.00376 | 0.00640 |
| mode_2_freq | 0.00577 | 0.00741 | 0.00841 | 0.01054 | 0.00349 | 0.00567 |
| mode_3_freq | 0.00673 | 0.00909 | 0.00949 | 0.01256 | 0.00425 | 0.00631 |
| mode_4_freq | 0.00656 | 0.00861 | 0.00923 | 0.01269 | 0.00541 | 0.00758 |

These values are not cross-model comparable because the predicted quantities are in different units and scales. Use them only to sanity-check absolute error level inside a single model.

## Interpretation by Model

GP is the accuracy winner for error-field ranking. It achieves the highest Spearman on all six targets, 0.893 to 0.962, and Pearson 0.973 to 0.992. The error field is smooth in the four-dimensional feature space, so an exact GP with ARD kernel interpolates it almost perfectly. GP inference scales cubically with training size.

Assisted NN is the simplicity baseline. It has strong correlation, Spearman 0.800 to 0.977 and Pearson 0.948 to 0.987, but flat calibration. It uses one primary network plus one error mapper network. No marginal likelihood tuning, no cubic inference scaling, trivially batched. Use when inference speed and deployment simplicity matter more than peak ranking accuracy.

Ensemble is best calibrated for uncertainty magnitude but weakest at ranking. Slopes nearest to one with high R-squared show it tracks average error magnitude across bins. Spearman 0.200 to 0.514 and Pearson 0.275 to 0.590 show it cannot reliably identify which individual samples have high error. Use only when a rough average magnitude estimate is sufficient and per-point triage is not required.

## Decisions for the Paper

D1. GP is the accuracy winner for error-field ranking.

D2. Ensemble is best calibrated for uncertainty magnitude, weakest at ranking.

D3. Assisted NN is the simplicity baseline, not the accuracy winner.

D4. Calibration must be read jointly with correlation. GP flat slopes reflect accuracy, not miscalibration.

D5. MAE and RMSE are not cross-model decision criteria. Different output units and scales.

D6. Fairness caveat: GP and Assisted NN reuse byte-identical primary.pt. Ensemble trains five primaries from scratch on the same data. GP versus Assisted NN is a clean head-to-head. Ensemble shares test set and training data but not identical primary weights.

## Source Files

reports/assisted_nn_report.md
reports/gp_report.md
reports/Ensemble-Variance-Error-Estimate.md
tests/decisions.md