# Adversarial Review: Learning the Error Landscape

**Title:** Adversarial Review: Learning the Error Landscape: Supervised Error Estimation for Neural Surrogates of Compliant Mechanisms  
**Author:** Reviewer Agent  
**Date:** \today

## Review Type

Adversarial research review. Attack claims, never the person. The burden of proof is on the claim.

## Reviewed Files

- writings/latex/main.tex
- writings/latex/subparts/introduction.tex
- writings/latex/subparts/related_work.tex
- writings/latex/subparts/methodology.tex
- writings/latex/subparts/experimental_setup.tex
- writings/latex/subparts/results.tex
- writings/latex/subparts/discussion.tex
- writings/latex/subparts/conclusion.tex
- writings/latex/subparts/appendix.tex
- writings/latex/references.bib
- tests/decisions.md
- tests/ensemble_test/core/model.py
- tests/ensemble_test/core/trainer.py
- tests/ensemble_test/src/main.py
- tests/ensemble_test/results/Ensemble-Variance-Error-Estimate.md
- tests/assisted_nn/results/analytics.md
- tests/gaussian_process/results/gp_report.md

## Overall Verdict

**FIX BEFORE PROCEEDING.** Several claims are unsupported, contradicted, or confounded. The paper is not ready as written.

## Summary of the Paper

The paper proposes learning the error field of a neural surrogate for a parametric SDOF compliant-mechanism FEA dataset (4 features, 6 targets, 1897 usable rows). Three error estimators are benchmarked on a shared held-out test set: (1) a supervised Assisted NN that regresses \|P - A\| directly from the input vector, (2) deep ensemble variance as an unsupervised proxy, and (3) a Gaussian process error surrogate fitted on top of the same frozen primary MLP. The paper claims the error field is learnable, that the GP is the accuracy winner for error ranking (Spearman 0.893--0.962, Pearson 0.973--0.992), and that the Assisted NN is the simplicity baseline. A fairness protocol is claimed in which GP and Assisted NN reuse byte-identical primary weights and identical error supervision.

## Strengths

- **Explicit metric hierarchy.** The paper correctly identifies correlation (Spearman/Pearson) as the primary cross-model metric and explicitly flags MAE/RMSE as within-model diagnostics only due to differing output units (D5 in tests/decisions.md). This is methodologically sound.
- **Fairness protocol for GP vs Assisted NN.** GP and Assisted NN reuse byte-identical `primary.pt`, identical error-mapper CSVs, and the same 190-row held-out test set. This makes the GP vs Assisted NN comparison a clean head-to-head (D6).
- **Honest caveats.** The paper acknowledges that the ensemble uses a different split (1327/284/286 vs 948/569/190/190), different seed (42 vs 41), and different primary weights. This is reported in methodology.tex and discussion.tex rather than hidden.
- **Consistent numerical results.** The correlation, MAE/RMSE, and calibration values in the paper match those in tests/decisions.md, tests/assisted_nn/results/analytics.md, tests/gaussian_process/results/gp_report.md, and tests/ensemble_test/results/Ensemble-Variance-Error-Estimate.md.
- **Cross-validation check.** Five-fold CV Spearman (0.898--0.944) is reported and is close to test performance, arguing against severe overfitting.

## Weaknesses, Inconsistencies, and Contradictions

### High Severity (Blocking)

#### H1: Ensemble size inconsistency (5 vs 10)

**Location:** writings/latex/subparts/methodology.tex (subsection subsec:ensemble_baseline) says "The deep ensemble baseline consists of 10 independently trained MLPs." writings/latex/subparts/discussion.tex (subsection subsec:tradeoffs) says "The ensemble trains five primaries from scratch." tests/decisions.md (D6) says the ensemble trains five primary models. The code default in tests/ensemble_test/core/model.py is `ensemble_size=10`.

**Problem:** The paper never resolves whether the ensemble has 5 or 10 members. This directly affects the reproducibility of the ensemble results and the interpretation of ensemble variance as an uncertainty estimator. A reader cannot determine from the paper what was actually run.

**Fix:** Resolve the discrepancy (check the actual checkpoint), state the ensemble size explicitly and consistently in methodology.tex, results.tex, discussion.tex, and appendix.tex, and match it to the code.

#### H2: Calibration interpretation ("flat slope = accuracy") is unsupported

**Location:** writings/latex/subparts/results.tex (subsection subsec:results_calibration), writings/latex/subparts/discussion.tex, writings/latex/subparts/conclusion.tex.

**Problem:** The paper interprets flat calibration slopes (GP: 0.005--0.088; Assisted NN: -0.000--0.143) as a "signature of accuracy" rather than miscalibration. This is a post-hoc rationalization with no supporting evidence. A flat slope could equally mean the model predicts near-constant error for all points (uninformative). The paper provides no reliability diagram, expected calibration error (ECE), or sharpness analysis to distinguish accuracy from uninformativeness. Moreover, GP calibration R² ranges 0.019--0.766 (mode_2_freq: R²=0.019), meaning the linear fit explains almost no variance for some targets --- this is not evidence of accuracy.

**Fix:** Remove the claim that flat slope implies accuracy, or support it with additional calibration diagnostics (reliability diagrams, ECE, sharpness). At minimum, reframe as an observation rather than an interpretation.

#### H3: No confidence intervals or significance testing for correlation differences

**Location:** writings/latex/subparts/results.tex (subsection subsec:results_correlation), writings/latex/subparts/discussion.tex.

**Problem:** GP vs Assisted NN Spearman differences are small on some targets (e.g., max_stress: 0.937 vs 0.932; mode_3: 0.893 vs 0.800). With n=190 test points, the standard error of Spearman is approximately 0.07. Differences of 0.05--0.07 are within noise. No paired significance test (e.g., Steiger's Z-test for dependent correlations) is reported. No confidence intervals are provided for any correlation value. The claim that GP "leads on 5 of 6 targets" is descriptive only.

**Fix:** Add bootstrap confidence intervals for all correlation values and a paired significance test between GP and Assisted NN per target. Apply multiple-comparison correction (6 targets x 2 metrics).

#### H4: MAE/RMSE table invites cross-model comparison despite caveat

**Location:** writings/latex/subparts/results.tex (subsection subsec:results_mae_rmse), writings/latex/subparts/appendix.tex.

**Problem:** The paper states MAE/RMSE are not cross-model comparable (Assisted NN and GP in normalized space; ensemble in raw output space), but then presents them side-by-side in the same table with no unit labels. A reader can easily (and incorrectly) read the ensemble's lower MAE (0.0035--0.0054) as evidence it is more accurate than GP (0.0058--0.0083) or Assisted NN (0.0071--0.0101).

**Fix:** Add unit columns to the MAE/RMSE table, present per-model only, or remove the side-by-side table entirely. Make the caveat visually prominent.

#### H5: Five-fold CV procedure undocumented

**Location:** writings/latex/subparts/results.tex (subsection subsec:results_cv), tests/decisions.md (D1).

**Problem:** Five-fold CV Spearman (0.898--0.944) is cited as supporting smoothness and ruling out leakage, but the CV procedure is not described in methodology.tex, and no CV code was found in tests/. It is unclear whether folds share the same frozen `primary.pt`, how splits are constructed, or whether test rows are truly disjoint from training folds.

**Fix:** Document the CV procedure (fold construction, whether primary weights are refit per fold, disjointness verification) in methodology.tex, or remove the CV claim.

#### H6: GP epoch mismatch

**Location:** writings/latex/subparts/methodology.tex (subsec:gp_surrogate), writings/latex/subparts/results.tex (subsec:results_training).

**Problem:** The paper states the GP trains for 500 full-batch Adam epochs at lr=0.1. The code default in tests/gaussian_process/src/gp_trainer.py is 200 epochs. These must be aligned.

**Fix:** Align the paper and code (state 500 in code, or 200 in paper, and verify which was actually used).

### Medium Severity (Major)

#### M1: Ensemble comparison is confounded

**Location:** writings/latex/subparts/methodology.tex (subsec:ensemble_baseline), writings/latex/subparts/experimental_setup.tex (subsec:splits_fairness), writings/latex/subparts/discussion.tex (subsec:threats).

**Problem:** The ensemble uses a different data split (1327/284/286, seed 42), different base weights (5 primaries trained from scratch), and a different test-set size (286 vs 190). The paper acknowledges this (D6) but still presents all three methods in one head-to-head table. The ensemble's weak correlation partly reflects different base predictions, not just the error method. The head-to-head ranking is therefore not a clean comparison.

**Fix:** Either (a) retrain the ensemble on the same split as Assisted NN/GP, or (b) present ensemble results in a separate table clearly labeled as not directly comparable, or (c) run ensemble members on the same primary weights as Assisted NN.

#### M2: Target normalization method not stated

**Location:** writings/latex/subparts/methodology.tex (subsec:primary_surrogate), writings/latex/subparts/experimental_setup.tex (subsec:dataset).

**Problem:** The paper states "targets are normalized" but does not specify the normalization method (min-max? z-score? mean-centering?). This affects reproducibility of the MAE/RMSE values in normalized space and the interpretation of the error field range (~0--0.54).

**Fix:** State the exact normalization procedure for targets and features.

#### M3: Error data construction not auditable from code

**Location:** tests/assisted_nnt/ (assisted NN code), writings/latex/subparts/methodology.tex.

**Problem:** The error mapper is supposed to regress \|P - A\|, but the code in tests/assisted_nnt/utils/data_loader.py splits the scaled dataset into train/error/val/test where the "error" split contains scaled features and scaled targets --- not \|P - A\| values. It is unclear how `error_df.csv` (containing \|P - A\|) is constructed.

**Fix:** Document how \|P - A\| is computed and stored for error-mapper training. Verify the code path matches the paper's description.

#### M4: Assisted NN training duration not reported

**Location:** writings/latex/subparts/methodology.tex (subsec:assisted_nn).

**Problem:** The paper states the error mapper trains using MSE loss but does not report the number of epochs. The code __main__ block uses 3000 epochs while the class default is 200. Without this, the simplicity claim (no tuning) is unsupported.

**Fix:** Report Assisted NN training epochs and any hyperparameter search performed.

### Low Severity (Minor)

#### m1: P-values reported as 0

**Location:** tests/assisted_nnt/results/analytics.md (pearson_p = 0).

**Problem:** Pearson p-values are reported as exactly 0, which is impossible. They should be reported as `<0.001` or in scientific notation.

#### m2: Fontspec requires XeLaTeX/LuaLaTeX

**Location:** writings/latex/main.tex (preamble).

**Problem:** The paper uses `fontspec` and states it must compile with XeLaTeX or LuaLaTeX (not pdfLaTeX). This should be noted in submission instructions.

#### m3: Terminology inconsistency

**Location:** writings/latex/subparts/discussion.tex (subsec:limitations is a section, but subsec:threats is a subsection).

**Problem:** The Limitations section (subsec:limitations) duplicates content from Threats to Validity (subsec:threats). Consider merging or distinguishing them clearly.

## Recommendations for Revision

1. Resolve the ensemble size (5 vs 10) and state it consistently everywhere.
2. Remove or support the "flat slope = accuracy" calibration interpretation with additional diagnostics.
3. Add bootstrap confidence intervals and paired significance tests for all correlation comparisons.
4. Add unit labels to the MAE/RMSE table or present per-model only; prevent cross-model misreading.
5. Document the 5-fold CV procedure or remove the CV claim.
6. Align GP epochs (500 in paper vs 200 in code default).
7. State the target normalization method explicitly.
8. Document how \|P - A\| error data is constructed and verify code matches paper.
9. Either retrain the ensemble on the same split as GP/Assisted NN, or clearly separate ensemble results from the clean head-to-head comparison.
10. Report Assisted NN training epochs and hyperparameter settings.

## Minor Typos and Formatting Issues

- P-values reported as exactly 0 in analytics.md --- report as `<0.001`.
- Discussion subsec:tradeoffs says "five primaries" while methodology says "10 independently trained MLPs" --- resolve.
- The Limitations section duplicates Threats to Validity content --- consider merging.
- Fontspec note: paper requires XeLaTeX/LuaLaTeX, not pdfLaTeX.

## Novelty and Prior Work Assessment

Based on references.bib and related_work.tex, the individual components are established:

- Drohmann & Carlberg (2015): GP for ROM error modeling --- directly related.
- Trehan et al. (2017): Supervised ML error prediction from surrogate features --- directly related.
- Lakshminarayanan et al. (2017): Deep ensembles for uncertainty --- directly related baseline.
- Deshpande et al. (2025): GP + DNN autoencoder for probabilistic surrogate modeling --- most similar prior work (hybrid NN/GP).
- Liu et al. (2020): SNGP --- mentioned as future work.
- Gopakumar et al. (2024): Conformal prediction --- mentioned as future work.

**Novelty classification:** Application / Empirical finding. The specific combination of (frozen MLP primary + separate GP error mapper + head-to-head benchmark vs Assisted NN and ensemble on a compliant-mechanism FEA dataset) appears to be a novel application, but the individual components (supervised error mapping, ensemble variance, GP error modeling) are all established. The paper does not claim methodological novelty; it claims an empirical finding (error field is learnable, GP is the best learner for it).

## Method and Metric Audit

### Metrics

- Spearman + Pearson: Standard, unit-agnostic. Appropriate as primary cross-model metric.
- MAE/RMSE: Correctly flagged as non-comparable across models.
- Calibration (10-bin binned scatter): Non-standard but defined.
- No confidence intervals for correlations.
- No multiple-comparison correction for 36 correlation values.

### Units

- Features: min-max scaled to [0,1].
- Targets: normalized (method not stated).
- Error: computed in normalized target space (range ~0--0.54).
- Ensemble: variance in raw output space (not comparable).

### Fairness

- GP vs Assisted NN: fair (identical `primary.pt`, same splits, same test set).
- Ensemble vs others: unfair (different split, seed, primary weights, test-set size). Acknowledged but unresolved.

## Code Audit (Read-Only)

### tests/assisted_nnt/

- [x] `models.py`: Primary and ErrorMapper both 4--32--32--6 ReLU MLP. Consistent with paper.
- [x] `trainer_errormapper.py`: MSE loss. Epochs: 3000 in __main__ vs 200 class default. Paper does not state.
- [x] Error data construction: unclear how \|P - A\| is computed and stored in `error_df.csv`. Not auditable from files read.

### tests/gaussian_process/

- [x] `gp_trainer.py`: Batched exact GP, RBF ARD, linear mean, float64, Adam lr=0.1.
- [x] Epochs: paper says 500, code default is 200. Mismatch.
- [x] `evaluator.py`: Correlation, MAE/RMSE, calibration computed correctly. Uses same `primary.pt`.

### tests/ensemble_test/

- [x] `model.py`: Default `ensemble_size=10`. Paper says 10 in methodology, 5 in discussion and decisions.md. Unresolved.
- [x] `trainer.py`: Each member trained separately with own optimizer. Early stopping patience=50.

## Blocking Issues (Must Fix Before Proceeding)

1. **Ensemble size inconsistency (5 vs 10).** Must resolve and state consistently.
2. **Calibration interpretation unsupported.** "Flat slope = accuracy" has no evidence.
3. **No confidence intervals or significance testing.** Correlation differences may be within noise.
4. **MAE/RMSE table invites cross-model comparison.** Despite text caveat, side-by-side presentation misleads.
5. **5-fold CV procedure undocumented.** Not in paper, not found in code.
6. **GP epoch mismatch.** Paper says 500, code default is 200.

## Major Issues

1. **Ensemble comparison is confounded.** Different split, seed, weights, test-set size. Not a clean head-to-head.
2. **Target normalization method not stated.** Affects reproducibility.
3. **Error data construction not auditable.** How \|P - A\| is computed is unclear from code.

## Minor Issues

1. P-values reported as exactly 0.
2. Fontspec requires XeLaTeX/LuaLaTeX (not pdfLaTeX).
3. Limitations section duplicates Threats to Validity content.

## Number of Issues by Severity

| Severity | Count | Examples |
|----------|-------|----------|
| High (Blocking) | 6 | H1--H6 |
| Medium (Major) | 4 | M1--M4 |
| Low (Minor) | 3 | m1--m3 |
| **Total** | **13** | |

## Section Requiring Major Revision

**Yes.** Section Results and Section Discussion require major revision. The results section presents the MAE/RMSE side-by-side table without units and interprets flat calibration slopes as accuracy without evidence. The discussion section contains the ensemble size inconsistency (5 vs 10) and the unsupported calibration interpretation. Additionally, the experimental setup section needs to document the CV procedure and target normalization method.

## What I Could Not Verify

- Whether `error_df.csv` contains \|P - A\| values or raw targets (code path not fully traced).
- SHA256 verification of byte-identical `primary.pt` (claimed in decisions.md, not independently verified).
- 5-fold CV code (not found in tests/).
- Whether GP actually trains 500 epochs (code default is 200).
- Whether ensemble uses 5 or 10 members (contradictory sources across paper, decisions.md, and code).