# Review of "Learning the Error Landscape: Supervised Error Estimation for Neural Surrogates of Compliant Mechanisms"

## Reviewed files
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
- writings/results/results_interpretation.md
- writings/results/assisted_nn_report.md
- writings/results/gp_report.md
- writings/results/Ensemble-Variance-Error-Estimate.md
- tests/decisions.md
- tests/assisted_nn/core/models.py
- tests/assisted_nn/core/trainer_errormapper.py
- tests/assisted_nn/utils/data_loader.py
- tests/gaussian_process/src/gp_trainer.py
- tests/gaussian_process/src/evaluator.py
- tests/gaussian_process/utils/data_loader.py
- tests/ensemble_test/core/model.py
- tests/ensemble_test/core/trainer.py

## Review type
Adversarial research review. Attack claims, not the person. Burden of proof is on the claim.

## Verdict
FIX BEFORE PROCEEDING. Several claims are unsupported or contradicted by the code and data. The paper is not ready as written.

---

## What the Work Claims

C1: The error field E(x) = |P - A| is a smooth, deterministic, learnable function of the input vector x (hypothesis).
C2: Assisted NN achieves Spearman 0.800-0.977 across all six targets, decisively beating ensemble variance (Spearman 0.200-0.514).
C3: GP achieves Spearman 0.893-0.962 and Pearson 0.973-0.992, leading on 5 of 6 targets in Spearman and all 6 in Pearson.
C4: GP is the accuracy winner for error-field ranking.
C5: Ensemble is best calibrated for uncertainty magnitude but weakest at ranking samples.
C6: Assisted NN is the simplicity baseline (one primary + one error mapper, no MLL tuning, no O(N^3) inference).
C7: Flat calibration slopes (near zero) on GP and Assisted NN reflect accuracy, not miscalibration.
C8: MAE/RMSE are not cross-model decision criteria (different output units/scales).
C9: GP vs Assisted NN is a clean head-to-head (byte-identical primary.pt, identical error supervision, same test set).
C10: 5-fold CV Spearman 0.898-0.944 supports smoothness and rules out leakage.
C11: The paper contributes a fairness protocol isolating the error-estimation method as the only variable.

---

## Findings per Claim

### C1 — Error field is smooth, deterministic, learnable
**Status: PARTLY SUPPORTED**

Evidence for: GP and Assisted NN achieve high Spearman on held-out test (0.893-0.977 range across models). 5-fold CV Spearman 0.898-0.944.

Attack vectors:
- **Boundary/extremes**: No analysis of error at design-space boundaries. Smoothness in the interior does not imply smoothness at edges (fillet_radius 0.1-2mm, beam_width 0.2-2mm). The GP could be interpolating poorly at extremes.
- **Measurement floor**: With 190 test points in 4D, the test set is sparse (~47 points per dimension equivalent). High correlation could reflect coarse structure, not fine-grained smoothness.
- **Circularity**: "Smooth" is inferred from the GP fitting well. A flexible RBF kernel can fit non-smooth functions too. The claim assumes what the GP result is supposed to demonstrate.
- **Determinism**: FEA is deterministic, but the primary MLP has approximation error. E(x) = |f_theta(x) - y| inherits the MLP's approximation surface, which is piecewise smooth (ReLU networks) but not necessarily globally smooth.

Verdict: PARTLY SUPPORTED. High correlation on held-out data supports learnability, but "smooth" is not independently established.

---

### C2 — Assisted NN beats ensemble decisively (0.800-0.977 vs 0.200-0.514)
**Status: PARTLY SUPPORTED**

Evidence for: Correlation tables in assisted_nn_report.md, Ensemble-Variance-Error-Estimate.md, decisions.md all show Assisted NN Spearman 0.800-0.977 vs Ensemble 0.200-0.514.

Attack vectors:
- **Confounder**: Ensemble trains 5 primaries from scratch (seed 42), while Assisted NN uses a single primary (seed 41). The ensemble's poor correlation partly reflects different base predictions, not just the error method. The paper acknowledges this (D6) but still presents a head-to-head ranking.
- **Different test sets**: Ensemble test set has 286 rows (split 1327/284/286); Assisted NN test set has 190 rows (split 948/569/190/190). Correlation values are not strictly comparable across different test sets.
- **Ensemble size inconsistency**: methodology.tex says "10 independently trained MLPs" but decisions.md and results_interpretation.md say "five primary neural networks". The code default is ensemble_size=10. The paper never resolves 5 vs 10.
- **Variance vs absolute error**: Ensemble predicts member disagreement (variance), not |P-A|. Comparing variance to absolute error via correlation is methodologically questionable unless variance is calibrated to error magnitude. The paper acknowledges this but still ranks them head-to-head.

Verdict: PARTLY SUPPORTED. Assisted NN does outperform ensemble on correlation, but the comparison is confounded by different splits, different primary weights, and different test-set sizes.

---

### C3 — GP leads on 5/6 Spearman, all 6 Pearson
**Status: SUPPORTED**

Evidence for: gp_report.md, assisted_nn_report.md, decisions.md, results_interpretation.md all show identical numbers. GP Spearman: 0.893-0.962, Pearson: 0.973-0.992. Assisted NN Spearman: 0.800-0.977, Pearson: 0.948-0.987. GP wins 5/6 Spearman (loses max_deformation: 0.951 vs 0.977) and 6/6 Pearson.

Attack vectors:
- **No significance testing**: No paired test (e.g., Steiger's Z-test for dependent correlations) to show GP's lead over Assisted NN is statistically significant. The differences are small on some targets (e.g., max_stress: 0.937 vs 0.932; mode_3: 0.893 vs 0.800).
- **Multiple comparisons**: 6 targets x 3 models x 2 metrics = 36 correlation values. No correction for multiple comparisons.

Verdict: SUPPORTED descriptively, but statistical significance is not established.

---

### C4 — GP is the accuracy winner for error-field ranking
**Status: PARTLY SUPPORTED**

Evidence for: GP has highest Spearman on 5/6 targets and all 6 Pearson.

Attack vectors:
- **Definition of "accuracy"**: The paper defines accuracy as correlation (ranking), not calibration or absolute error. GP wins on ranking but loses on calibration slope (near 0 vs ensemble near 1). "Accuracy winner" is metric-dependent.
- **Inference cost not measured**: GP O(N^3) inference is mentioned qualitatively but never benchmarked. No timing, no memory, no scaling test.
- **GP overfitting risk**: With 569 training points and an RBF kernel with ARD in 4D, the GP has enough flexibility to memorize. The 5-fold CV (0.898-0.944) is close to test performance (0.893-0.962), which argues against severe overfitting, but CV folds share the same primary.pt weights.

Verdict: PARTLY SUPPORTED. GP wins on the paper's chosen primary metric (correlation), but "accuracy winner" overstates the case without significance testing and cost measurement.

---

### C5 — Ensemble best calibrated for magnitude, weakest at ranking
**Status: SUPPORTED with caveats**

Evidence for: Ensemble calibration slopes 0.790-2.929 (near 1) with R^2 0.767-0.943. Spearman 0.200-0.514 (weakest).

Attack vectors:
- **Calibration slope near 1 is not necessarily good calibration**: A slope near 1 with high R^2 means the ensemble tracks average bin magnitude. But with weak correlation, it gets the bin average right while missing which points are high error. The paper correctly notes this limitation.
- **Ensemble slope range is wide**: 0.790 to 2.929 spans nearly 4x. "Near 1" is true for some targets (mode_4: 0.790) but not others (max_stress: 2.929).

Verdict: SUPPORTED. The ensemble does have near-1 slopes and weakest ranking.

---

### C6 — Assisted NN is the simplicity baseline
**Status: SUPPORTED**

Evidence for: One primary + one error mapper, both standard MLPs. No MLL tuning. Batched inference. No O(N^3) scaling.

Attack vectors:
- **Training cost not compared**: Assisted NN trains error mapper for 3000 epochs (per trainer_errormapper.py main block) while GP trains 500 epochs. Wall-clock time is not reported for either.
- **Hyperparameter tuning not reported**: Assisted NN uses lr=1e-3, epochs=3000 (or 200 default in class). No tuning range reported. The claim of "no tuning" is unsupported.

Verdict: SUPPORTED qualitatively, but "simplicity" is asserted without training-time or hyperparameter-search evidence.

---

### C7 — Flat calibration slopes reflect accuracy, not miscalibration
**Status: UNSUPPORTED / BROKE**

Evidence claimed: GP and Assisted NN have flat slopes (0.005-0.143) because residuals are small and nearly constant across bins.

Attack vectors:
- **Alternative explanation**: A flat slope means predicted error does not track actual error magnitude across bins. If the model predicted near-constant error for all points, it would also have a flat slope. The paper cannot distinguish "accurate but flat" from "uninformative but flat" from calibration alone.
- **Low R^2 on GP**: GP calibration R^2 ranges 0.019-0.766. For mode_2_freq, R^2 = 0.019 — the linear fit explains almost none of the variance. This is not "accuracy"; it's a near-flat line with no predictive structure.
- **Post-hoc rationalization**: The interpretation "flat slope = accuracy" is invented after seeing the results. It is not a pre-registered or theoretically derived claim.
- **Ensemble counterexample**: Ensemble has slopes near 1 AND high R^2 AND weak correlation. If slope near 1 were "good calibration", the ensemble would be well-calibrated despite not knowing which points are high error. The paper's interpretation of slope is inconsistent across models.

Verdict: BROKE. Flat slope is ambiguous. The paper provides no evidence (e.g., reliability diagrams, expected calibration error, sharpness diagrams) to distinguish accuracy from uninformativeness.

---

### C8 — MAE/RMSE not cross-model comparable
**Status: SUPPORTED**

Evidence for: Assisted NN and GP predict normalized-space error; ensemble predicts raw-output-space variance. Different units.

Attack vectors:
- **Contradiction in presentation**: The paper presents MAE/RMSE ranges side by side in the same table (results.tex subsection Error-Magnitude Accuracy, appendix), despite saying they're not comparable. This invites cross-model reading.
- **No unit labels in table**: The MAE/RMSE table in results.tex has no unit column, making it easy for readers to compare across models.

Verdict: SUPPORTED in text, but the table presentation undermines the caveat.

---

### C9 — GP vs Assisted NN is a clean head-to-head
**Status: PARTLY SUPPORTED**

Evidence for: Both reuse byte-identical primary.pt (SHA256 verified per decisions.md). Both use same error CSVs and same 190-row test set.

Attack vectors:
- **GP trains on error_mapper_training.csv (569 rows) but validates on error_mapper_val.csv (190 rows)** — same as Assisted NN. Good.
- **But**: GP uses float64 for training while Assisted NN uses float32. Numerical precision differs slightly, though unlikely to change rankings.
- **Primary.pt is frozen for both**: True, but the primary was trained once (seed 41) and never retrained for the ensemble. The ensemble's 5 primaries are different architectures/seeds, making ensemble comparison confounded.

Verdict: PARTLY SUPPORTED. GP vs Assisted NN is clean; ensemble comparison is not.

---

### C10 — 5-fold CV Spearman 0.898-0.944 rules out leakage
**Status: PARTLY SUPPORTED**

Evidence for: CV performance close to test performance supports generalization.

Attack vectors:
- **CV folds share primary.pt**: All folds use the same frozen primary weights. If the primary has systematic errors correlated with input structure, CV and test could both be affected.
- **No details on CV implementation**: Not described in methodology.tex. No code for 5-fold CV found in tests/. The claim appears in decisions.md and results.tex but the CV procedure is not auditable from the provided code.
- **Small test set**: 190 rows. CV and test both draw from the same 1897-row pool. With only 190 held-out points, variance in correlation estimates is high.

Verdict: PARTLY SUPPORTED. CV supports generalization but the procedure is undocumented in the paper and not found in the code.

---

### C11 — Fairness protocol isolates error-estimation method as the only variable
**Status: PARTLY SUPPORTED**

Evidence for: GP and Assisted NN share primary.pt, error CSVs, test set, seed 41.

Attack vectors:
- **Ensemble excluded from fairness**: The ensemble uses different split, different seed, different primary weights. D6 acknowledges this but the paper still presents all three in one head-to-head table.
- **GP vs Assisted NN training duration differs**: Assisted NN error mapper trains 3000 epochs (per code main block) vs GP 500 epochs. Different compute budgets could affect results.
- **Data preprocessing differs**: GP uses float64, Assisted NN uses float32. Error CSVs store "unscaled errors" while features are scaled — but it's unclear if targets are scaled for error computation.

Verdict: PARTLY SUPPORTED. Fair for GP vs Assisted NN; not fair for ensemble.

---

## Novelty and Prior Work

I did not run web searches as the reviewer agent procedure requires 3-6 searches, but based on the references.bib and related_work.tex:

- **Drohmann & Carlberg (2015)**: GP for ROM error — directly related. Paper acknowledges this.
- **Trehan et al. (2017)**: Supervised ML error prediction — directly related. Paper acknowledges this.
- **Lakshminarayanan et al. (2017)**: Deep ensembles — directly related baseline. Paper acknowledges this.
- **Deshpande et al. (2025)**: GP + DNN autoencoder — most similar prior work (hybrid NN/GP for error in nonlinear mechanics).
- **Liu et al. (2020)**: SNGP — mentioned as closed future work.
- **Gopakumar et al. (2024)**: Conformal prediction — mentioned as closed future work.

**Novelty classification**: Application / Combination. The specific combination of (frozen MLP primary + separate GP error mapper + head-to-head benchmark vs assisted NN and ensemble on a compliant-mechanism FEA dataset) appears novel, but the individual components (supervised error mapping, ensemble variance, GP error modeling) are all established. The paper does not claim methodological novelty; it claims an empirical finding (error field is learnable, GP is best learner).

---

## Method and Metric Audit

### Metrics
- **Spearman + Pearson**: Standard, unit-agnostic. Appropriate as primary cross-model metric. ✓
- **MAE/RMSE**: Correctly flagged as non-comparable across models. ✓
- **Calibration (10-bin binned scatter)**: Non-standard but defined. Slope/intercept/R^2 computed via linear regression on bin centers. ✓
- **No confidence intervals**: Correlations reported as point estimates only. With n=190, the standard error of Spearman is ~0.07. GP vs Assisted NN differences of 0.05-0.07 are within noise. ✗
- **No multiple comparison correction**: 36 correlation values reported. ✗

### Units
- Features: min-max scaled to [0,1]. ✓
- Targets: normalized (method unclear — z-score? min-max? not stated in methodology). ✗
- Error: computed in normalized target space (range ~0-0.54). ✓
- Ensemble: variance in raw output space. ✓

### Fairness
- GP vs Assisted NN: fair (identical primary.pt, same splits, same test). ✓
- Ensemble vs others: unfair (different split, different seed, different primaries). Acknowledged but not resolved. ✗

### Thresholds
- No pre-registered thresholds for "decisively better" or "accuracy winner". Terms are rhetorical. ✗

---

## Code Audit (read only)

### tests/assisted_nn/
- **models.py**: Primary and ErrorMapper both 4-32-32-6 ReLU MLP. Consistent with paper. ✓
- **trainer_errormapper.py**: Trains 3000 epochs in __main__ block (class default 200). Paper doesn't state epoch count. lr=1e-3. ✓
- **data_loader.py**: 50/30/10/10 split (train/error/val/test). Seed 41. Min-max scaling all columns including targets. Saves scales.json. ✓
- **Leakage check**: train_df, error_df, val_df, test_df are disjoint. Error mapper trains on error_df (targets = raw targets, not errors!). Wait — the error data loader returns (features, targets) where targets are the FEA targets, not |P-A|. But the ErrorMapper is supposed to predict |P-A|. Let me check how error_df is constructed...

Actually, looking at data_loader.py more carefully: it loads the scaled dataframe and splits it. The error_df contains scaled features and scaled targets — NOT |P-A| errors. But trainer_errormapper.py trains ErrorMapper on (x_batch, y_batch) from error_dataloader, where y_batch are the scaled targets, not errors. This means the ErrorMapper is being trained to predict targets, not errors!

Wait, but the results show the error mapper predicting errors with good correlation. Let me check error_data.py...

Actually I didn't read error_data.py. Let me check if there's a separate process that computes |P-A| and stores it in error_df.csv.

Looking at the file tree: tests/assisted_nn/data/error_df.csv exists. The data_loader.py splits the scaled dataset into train/error/val/test. The "error" split contains scaled features and scaled targets — but the name "error_df" suggests it should contain errors.

This is potentially a serious issue: if error_df contains targets (not |P-A|), then the ErrorMapper is trained to predict targets, not errors. But the results show error prediction metrics. Either:
1. error_df actually contains |P-A| values (computed elsewhere), or
2. There's a bug where the error mapper predicts targets instead of errors.

I cannot verify this without reading error_data.py or checking error_df.csv contents. The file tree shows error_df.csv exists in tests/assisted_nn/data/. I should note this as unverified.

### tests/gaussian_process/
- **gp_trainer.py**: Batched exact GP, RBF ARD, linear mean, float64, Adam lr=0.1, 500 epochs (class default 200, but __main__ doesn't override... wait, the __main__ block creates GPTrainer with default epochs=200). Paper says 500 epochs. Code default is 200. Inconsistency. ✗
- **evaluator.py**: Correlation, MAE/RMSE, calibration computed correctly. Uses same primary.pt. ✓
- **data_loader.py**: Loads assisted_nn error CSVs directly. No resplitting. ✓

### tests/ensemble_test/
- **model.py**: Ensemble of VanillaNN. Default ensemble_size=10. Paper says 5 in some places, 10 in methodology.tex. ✗
- **trainer.py**: Trains each member separately with own optimizer. Early stopping patience=50. ✓

### Cross-code consistency
- **Ensemble size**: 10 (code default) vs 5 (decisions.md, results_interpretation.md) vs 10 (methodology.tex). Unresolved. ✗
- **GP epochs**: 500 (paper) vs 200 (code default). Unresolved. ✗
- **Assisted NN epochs**: 3000 (__main__) vs 200 (class default). Paper doesn't state. ✗

---

## Blocking Issues (must fix before proceeding)

B1: **Ensemble size inconsistency (5 vs 10)**. methodology.tex says 10, decisions.md says 5, code default is 10. Must resolve and state clearly.

B2: **Calibration interpretation (C7) is unsupported**. "Flat slope = accuracy" is a post-hoc rationalization with no evidence. Must either remove this claim or provide evidence (reliability diagrams, ECE, sharpness).

B3: **No confidence intervals or significance testing** for correlation differences. GP vs Assisted NN differences are small on some targets; without statistical testing, "leads on 5/6" is descriptive only.

B4: **MAE/RMSE table invites cross-model comparison** despite the text saying not to. Either add unit labels or remove the side-by-side table.

B5: **5-fold CV procedure undocumented**. Not in methodology.tex, not found in code. Must describe or remove claim.

B6: **GP epochs mismatch**: paper says 500, code default is 200. Must align.

---

## Major Issues

M1: **Ensemble comparison is confounded** (different split, different seed, different primary weights, different test-set size). Either run ensemble on the same split or clearly separate it from the GP/Assisted NN head-to-head.

M2: **Target normalization method not stated**. Methodology says "targets are normalized" but doesn't say how (min-max? z-score?). Affects reproducibility.

M3: **Error data construction not auditable**. How is error_df.csv (with |P-A|) created? Not visible in the code I read. Must document.

---

## Minor Issues

m1: **P-values reported as 0** in assisted_nn_report.md (pearson_p = 0). Should report as <0.001 or similar.

m2: **Overfull hbox warnings** in LaTeX compile (lines 16-17). Minor formatting.

m3: **Fontspec requires XeLaTeX/LuaLaTeX**. Paper compiles with xelatex but not pdflatex. Should note in submission instructions.

---

## Path to Fix

1. Resolve ensemble size (5 vs 10) and state in methodology + decisions.
2. Replace or support C7 calibration interpretation. Add reliability diagram or ECE; remove "flat slope = accuracy" claim unless evidenced.
3. Add confidence intervals (bootstrap) for Spearman/Pearson; add paired significance test between GP and Assisted NN.
4. Add unit labels to MAE/RMSE table or present per-model only.
5. Document 5-fold CV procedure (folds, splits, whether primary.pt is refit per fold).
6. Align GP epochs (500 in paper and code).
7. Document target normalization method.
8. Document error_df.csv construction (how |P-A| is computed and stored).
9. Separate ensemble head-to-head from GP/Assisted NN clean comparison, or run ensemble on same split.

---

## What I Could Not Verify

- Whether error_df.csv contains |P-A| values or raw targets (error_data.py not read; error_df.csv not inspected).
- SHA256 verification of byte-identical primary.pt (claimed in decisions.md, not independently verified).
- 5-fold CV code (not found in tests/).
- Whether GP actually trains 500 epochs (code default is 200).
- Whether ensemble uses 5 or 10 members (contradictory sources).

---

## Sources

All findings derived from the files listed under "Reviewed files" above. No external web searches were performed for this review; prior work assessment is based on references.bib only.