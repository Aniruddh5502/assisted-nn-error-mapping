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
- tests/assisted_nn/core/train.py
- tests/assisted_nn/core/trainer_errormapper.py
- tests/assisted_nn/utils/data_loader.py
- tests/assisted_nn/utils/error_data.py
- tests/gaussian_process/src/gp_trainer.py
- tests/gaussian_process/utils/data_loader.py
- tests/ensemble_test/src/main.py
- tests/ensemble_test/core/model.py
- tests/ensemble_test/core/trainer.py
- tests/ensemble_test/utils/data_processing.py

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

Evidence for: GP and Assisted NN achieve high Spearman on held-out test (0.893-0.977 range across models). 5-fold CV Spearman 0.898-0.944 reported in results.tex.

Attack vectors:
- **Boundary/extremes**: No analysis of error at design-space boundaries. Smoothness in the interior does not imply smoothness at edges (fillet_radius 0.1-2mm, beam_width 0.2-2mm). The GP could be interpolating poorly at extremes.
- **Measurement floor**: With 190 test points in 4D, the test set is sparse (~47 points per dimension equivalent). High correlation could reflect coarse structure, not fine-grained smoothness.
- **Circularity**: "Smooth" is inferred from the GP fitting well. A flexible RBF kernel with ARD can fit non-smooth functions too. The claim assumes what the GP result is supposed to demonstrate.
- **Determinism**: FEA is deterministic, but the primary MLP has approximation error. E(x) = |f_theta(x) - y| inherits the MLP's approximation surface, which is piecewise smooth (ReLU networks) but not necessarily globally smooth. The ReLU kinks are not addressed.
- **Code alignment**: error_data.py computes abs_error = |preds - y_true| in float32 on scaled data, then saves error_mapper_training.csv. The error field is constructed correctly (not a bug), but the smoothness claim rests entirely on correlation results, not on any independent smoothness test (e.g., derivative analysis, Lipschitz estimation).

Verdict: PARTLY SUPPORTED. High correlation on held-out data supports learnability, but "smooth" and "deterministic" are not independently established.

---

### C2 — Assisted NN beats ensemble decisively (0.800-0.977 vs 0.200-0.514)
**Status: PARTLY SUPPORTED**

Evidence for: Correlation tables in assisted_nn_report.md, Ensemble-Variance-Error-Estimate.md, decisions.md all show Assisted NN Spearman 0.800-0.977 vs Ensemble 0.200-0.514. Appendix table in appendix.tex matches exactly.

Attack vectors:
- **Confounder**: Ensemble trains 10 primaries from scratch (seed 42), while Assisted NN uses a single primary (seed 41). The ensemble's poor correlation partly reflects different base predictions, not just the error method. The paper acknowledges this in discussion.tex but still presents all three in one head-to-head table.
- **Different test sets**: Ensemble test set has 286 rows (split 1327/284/286); Assisted NN test set has 190 rows (split 948/569/190/190). Correlation values are not strictly comparable across different test sets.
- **Variance vs absolute error**: Ensemble predicts member disagreement (variance), not |P-A|. Comparing variance to absolute error via correlation is methodologically questionable unless variance is calibrated to error magnitude. The paper acknowledges this but still ranks them head-to-head.
- **Ensemble size**: methodology.tex and discussion.tex say 10 members; code default is ensemble_size=10. decisions.md and results_interpretation.md say 5. The paper's own subparts are consistent at 10; the external decision documents are the outlier.

Verdict: PARTLY SUPPORTED. Assisted NN does outperform ensemble on correlation, but the comparison is confounded by different splits, different primary weights, and different test-set sizes.

---

### C3 — GP leads on 5/6 Spearman, all 6 Pearson
**Status: SUPPORTED descriptively**

Evidence for: gp_report.md, assisted_nn_report.md, decisions.md, results_interpretation.md, results.tex, appendix.tex all show identical numbers. GP Spearman: 0.893-0.962, Pearson: 0.973-0.992. Assisted NN Spearman: 0.800-0.977, Pearson: 0.948-0.987. GP wins 5/6 Spearman (loses max_deformation: 0.951 vs 0.977) and 6/6 Pearson.

Attack vectors:
- **No significance testing**: No paired test (e.g., Steiger's Z-test for dependent correlations) to show GP's lead over Assisted NN is statistically significant. The differences are small on some targets (e.g., max_stress: 0.937 vs 0.932; mode_3: 0.893 vs 0.800).
- **Multiple comparisons**: 6 targets x 3 models x 2 metrics = 36 correlation values. No correction for multiple comparisons.
- **No confidence intervals**: Correlations reported as point estimates only. With n=190, the standard error of Spearman is ~0.07. GP vs Assisted NN differences of 0.05-0.07 are within noise.

Verdict: SUPPORTED as descriptive statistics, but statistical significance is not established. The claim "leads on 5 of 6" is true arithmetically but not shown to be meaningful.

---

### C4 — GP is the accuracy winner for error-field ranking
**Status: PARTLY SUPPORTED**

Evidence for: GP has highest Spearman on 5/6 targets and all 6 Pearson. Appendix table confirms.

Attack vectors:
- **Definition of "accuracy"**: The paper defines accuracy as correlation (ranking), not calibration or absolute error. GP wins on ranking but has near-zero calibration slopes (0.005-0.088) and low R^2 on some targets (mode_2_freq: R^2=0.019). "Accuracy winner" is metric-dependent.
- **Inference cost not measured**: GP O(N^3) inference is mentioned qualitatively but never benchmarked. No timing, no memory, no scaling test.
- **GP overfitting risk**: With 569 training points and an RBF kernel with ARD in 4D, the GP has enough flexibility to memorize. The 5-fold CV (0.898-0.944) is close to test performance (0.893-0.962), which argues against severe overfitting, but CV folds share the same primary.pt weights.
- **GP trains in float64, Assisted NN in float32**: Numerical precision differs slightly, though unlikely to change rankings.

Verdict: PARTLY SUPPORTED. GP wins on the paper's chosen primary metric (correlation), but "accuracy winner" overstates the case without significance testing and cost measurement.

---

### C5 — Ensemble best calibrated for magnitude, weakest at ranking
**Status: SUPPORTED with caveats**

Evidence for: Ensemble calibration slopes 0.790-2.929 (near 1) with R^2 0.767-0.943. Spearman 0.200-0.514 (weakest). Appendix table confirms.

Attack vectors:
- **Calibration slope near 1 is not necessarily good calibration**: A slope near 1 with high R^2 means the ensemble tracks average bin magnitude. But with weak correlation, it gets the bin average right while missing which points are high error. The paper correctly notes this limitation.
- **Ensemble slope range is wide**: 0.790 to 2.929 spans nearly 4x. "Near 1" is true for some targets (mode_4: 0.790) but not others (max_stress: 2.929).
- **Code check**: ensemble_test/src/main.py computes calibration via linear regression on bin centers (avg_predicted_std vs actual_rmse), slope/intercept/R^2. Matches paper.

Verdict: SUPPORTED. The ensemble does have near-1 slopes (on average) and weakest ranking.

---

### C6 — Assisted NN is the simplicity baseline
**Status: SUPPORTED qualitatively**

Evidence for: One primary + one error mapper, both standard MLPs (4-32-32-6). No MLL tuning. Batched inference. No O(N^3) scaling. methodology.tex and discussion.tex both support this.

Attack vectors:
- **Training cost not compared**: Assisted NN trains error mapper for 3000 epochs (__main__ block of trainer_errormapper.py; class default is 200). GP trains 200 epochs (code default; methodology.tex says 200). Wall-clock time is not reported for either.
- **Hyperparameter tuning not reported**: Assisted NN uses lr=1e-3, epochs=3000 (or 200 default in class). No tuning range reported. The claim of "no tuning" is unsupported — lr and epochs were chosen somehow.
- **Primary training**: Primary trains 40 epochs at lr=1e-4 (train.py). Not compared to ensemble's 100 epochs max with early stopping.

Verdict: SUPPORTED qualitatively, but "simplicity" is asserted without training-time or hyperparameter-search evidence.

---

### C7 — Flat calibration slopes reflect accuracy, not miscalibration
**Status: BROKE / UNSUPPORTED**

Evidence claimed: GP and Assisted NN have flat slopes (0.005-0.143) because residuals are small and nearly constant across bins.

Attack vectors:
- **Alternative explanation**: A flat slope means predicted error does not track actual error magnitude across bins. If the model predicted near-constant error for all points, it would also have a flat slope. The paper cannot distinguish "accurate but flat" from "uninformative but flat" from calibration alone.
- **Low R^2 on GP**: GP calibration R^2 ranges 0.019-0.766. For mode_2_freq, R^2 = 0.019 — the linear fit explains almost none of the variance. This is not "accuracy"; it's a near-flat line with no predictive structure.
- **Post-hoc rationalization**: The interpretation "flat slope = accuracy" is invented after seeing the results. It is not a pre-registered or theoretically derived claim.
- **Ensemble counterexample**: Ensemble has slopes near 1 AND high R^2 AND weak correlation. If slope near 1 were "good calibration", the ensemble would be well-calibrated despite not knowing which points are high error. The paper's interpretation of slope is inconsistent across models.
- **No additional diagnostics**: No reliability diagrams, expected calibration error, or sharpness diagrams are reported to distinguish accuracy from uninformativeness.

Verdict: BROKE. Flat slope is ambiguous. The paper provides no evidence to distinguish accuracy from uninformativeness.

---

### C8 — MAE/RMSE not cross-model comparable
**Status: SUPPORTED in text, undermined by presentation**

Evidence for: Assisted NN and GP predict normalized-space error; ensemble predicts raw-output-space variance. Different units. methodology.tex, results.tex, and appendix.tex all state this caveat.

Attack vectors:
- **Contradiction in presentation**: The paper presents MAE/RMSE ranges side by side in the same table (results.tex Error-Magnitude Accuracy, appendix), despite saying they're not comparable. This invites cross-model reading.
- **No unit labels in table**: The MAE/RMSE table in results.tex has a "Space / Units" column but readers may still compare across rows. The ensemble's raw-space MAE (0.0035-0.0054) looks smaller than GP's normalized-space MAE (0.0058-0.0083), which could mislead.

Verdict: SUPPORTED in text, but the table presentation undermines the caveat.

---

### C9 — GP vs Assisted NN is a clean head-to-head
**Status: PARTLY SUPPORTED**

Evidence for: Both reuse byte-identical primary.pt (claimed in decisions.md). Both use same error CSVs (error_mapper_training.csv, error_mapper_val.csv) and same 190-row test set. Both use seed 41. Code confirms: gp_trainer.py loads assisted_nn error CSVs directly via load_experiment_data(); no resplitting.

Attack vectors:
- **GP trains in float64, Assisted NN in float32**: Numerical precision differs.
- **Training duration differs**: Assisted NN error mapper trains 3000 epochs (__main__) vs GP 200 epochs (code default). Different compute budgets could affect results, though the paper says this is intentional (MLP step budgets don't transfer to GP MLL fitting).
- **Primary.pt frozen for both**: True for GP and Assisted NN. But ensemble trains 10 primaries from scratch, making ensemble comparison confounded.
- **SHA256 verification**: claimed in decisions.md but not independently verified in this review.

Verdict: PARTLY SUPPORTED. GP vs Assisted NN is clean; ensemble comparison is not.

---

### C10 — 5-fold CV Spearman 0.898-0.944 rules out leakage
**Status: PARTLY SUPPORTED**

Evidence for: CV performance close to test performance supports generalization. Reported in experimental_setup.tex and results.tex.

Attack vectors:
- **CV folds share primary.pt**: All folds use the same frozen primary weights. If the primary has systematic errors correlated with input structure, CV and test could both be affected.
- **No details on CV implementation**: Not described in methodology.tex beyond one sentence. No code for 5-fold CV found in tests/. The claim is not auditable from the provided code.
- **Small test set**: 190 rows. CV and test both draw from the same 1897-row pool. With only 190 held-out points, variance in correlation estimates is high.
- **Stratification unclear**: "random stratified splitting over the 4-D feature space" is vague. How is stratification done on continuous features? Not specified.

Verdict: PARTLY SUPPORTED. CV supports generalization but the procedure is undocumented in the paper and not found in the code.

---

### C11 — Fairness protocol isolates error-estimation method as the only variable
**Status: PARTLY SUPPORTED**

Evidence for: GP and Assisted NN share primary.pt, error CSVs, test set, seed 41. Code confirms GP loads Assisted NN's error CSVs directly.

Attack vectors:
- **Ensemble excluded from fairness**: The ensemble uses different split (1327/284/286 vs 948/569/190/190), different seed (42 vs 41), different primary weights (10 from scratch vs 1 frozen). D6 acknowledges this but the paper still presents all three in one head-to-head table.
- **GP vs Assisted NN training duration differs**: 3000 epochs (Assisted NN __main__) vs 200 epochs (GP). Different compute budgets.
- **Data preprocessing differs**: GP uses float64, Assisted NN uses float32. Error CSVs store unscaled errors while features are scaled — but the error_data.py pipeline computes errors correctly in scaled space.

Verdict: PARTLY SUPPORTED. Fair for GP vs Assisted NN; not fair for ensemble.

---

## Novelty and Prior Work

Web searches were run on 4 specific queries. Key prior work identified:

1. **Drohmann & Carlberg (2015)** — "The ROMES Method for Statistical Modeling of Reduced-Order-Model Error" (SIAM/ASA J. UQ). GP models ROM error directly. Directly related; acknowledged in related_work.tex.
2. **Trehan et al. (2017)** — "Error modeling for surrogates of dynamical systems using machine learning" (arXiv:1701.03240, IJNME). Supervised ML regression from surrogate features to predict surrogate-model error, using random forests and LASSO. Directly related; acknowledged.
3. **Lakshminarayanan et al. (2017)** — "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles" (NeurIPS 2017). Foundational deep ensembles paper. Acknowledged as baseline.
4. **Deshpande et al. (2025)** — "Gaussian process regression + deep neural network autoencoder for probabilistic surrogate modeling in nonlinear mechanics of solids" (CMAME, arXiv:2407.10732). GP + DNN autoencoder hybrid for uncertainty in nonlinear mechanics. **Strongest competing prior work** — most similar hybrid NN/GP design. Acknowledged.
5. **Liu et al. (2020)** — SNGP (NeurIPS 2020). Mentioned as closed future work.
6. **Gopakumar et al. (2024)** — Conformal prediction for surrogate model UQ (arXiv:2408.09881). Mentioned as closed future work.
7. **Barwey et al. (2023)** — Interpretable error indication for GNN surrogates (arXiv:2311.07548). Error tagging, not scalar magnitude regression. Acknowledged.
8. **Li et al. (2023)** — GP surrogate models for neural networks (PMLR v216). Learning GP kernels empirically from NN behavior. Acknowledged.
9. **Chavare (2026)** — Deep ensembles vs MC dropout on crash-simulation surrogates (arXiv:2607.18294). Engineering application of ensembles. Acknowledged.

**Novelty classification: Application / Combination.**
- The individual components (supervised error mapping, ensemble variance, GP error modeling) are all established in prior work.
- The specific combination of (frozen MLP primary + separate supervised error mapper + GP error surrogate + head-to-head benchmark vs ensemble on a compliant-mechanism FEA dataset) appears novel as an application, but the paper does not claim methodological novelty.
- The paper's main novelty claim is empirical: the error field is learnable, and GP is the best learner for it on this dataset.
- **Novelty gap**: Deshpande et al. (2025) already combines GP with DNN for probabilistic surrogate modeling in nonlinear mechanics. The paper should more clearly distinguish its contribution (supervised error field learning on top of a frozen MLP, benchmarked against assisted NN and ensemble) from Deshpande's GP+autoencoder latent-space approach.

---

## Method and Metric Audit

### Metrics
- **Spearman + Pearson**: Standard, unit-agnostic. Appropriate as primary cross-model metric. ✓
- **MAE/RMSE**: Correctly flagged as non-comparable across models. ✓
- **Calibration (10-bin binned scatter)**: Non-standard but defined. Slope/intercept/R^2 computed via linear regression on bin centers. ✓
- **No confidence intervals**: Correlations reported as point estimates only. With n=190, SE of Spearman ~0.07. GP vs Assisted NN differences of 0.05-0.07 are within noise. ✗
- **No multiple comparison correction**: 36 correlation values reported. ✗
- **No pre-registered thresholds**: "decisively better", "accuracy winner" are rhetorical, not defined. ✗

### Units
- Features: min-max scaled to [0,1] using train-split bounds only. ✓
- Targets: "normalized" — method not stated (min-max? z-score?). Not specified in methodology.tex. ✗
- Error: computed in normalized target space (range ~0-0.54). ✓
- Ensemble: variance in raw output space. ✓

### Fairness
- GP vs Assisted NN: fair (identical primary.pt, same splits, same test, same seed). ✓
- Ensemble vs others: unfair (different split, different seed, different primaries, different test-set size). Acknowledged but not resolved. ✗

### Code vs paper consistency
- **Ensemble size**: methodology.tex says 10, discussion.tex says 10, code default is 10. decisions.md and results_interpretation.md say 5. The paper subparts are consistent; external decision docs are not. ✗ (minor, in external docs only)
- **GP epochs**: methodology.tex says 200, results.tex says "converged around 200", code default is 200. gp_trainer.py docstring says 500 (stale). Consistent at 200 in paper and code default. ✓
- **Assisted NN epochs**: methodology.tex says 3000, trainer_errormapper.py __main__ uses 3000, class default is 200. Consistent between paper and __main__. ✓
- **Primary epochs**: train.py uses 40 epochs, lr=1e-4, seed=41. methodology.tex says 40 epochs, lr=1e-4. ✓
- **Architecture**: models.py Primary/ErrorMapper both 4-32-32-6 ReLU MLP, linear output. methodology.tex says 4-32-32-6. ✓
- **Error data construction**: error_data.py reads error_df.csv and val_df.csv (scaled features + scaled targets), runs primary.pt inference, computes abs(preds - y_true), saves error_mapper_training.csv/val.csv. Correctly constructs |P-A| in scaled space. ✓
- **5-fold CV**: Not found in any code file. experimental_setup.tex describes it but no implementation exists in tests/. ✗
- **Byte-identical primary.pt**: Claimed in decisions.md. Not independently verified (no SHA256 check performed in this review). ⚠️

### Thresholds
- No pre-registered thresholds for "decisively better" or "accuracy winner". Terms are rhetorical. ✗

---

## Code Audit (read only)

### tests/assisted_nn/
- **models.py**: Primary and ErrorMapper both 4-32-32-6 ReLU MLP. Consistent with paper. ✓
- **train.py**: PrimaryTrainer, lr=1e-4, epochs=40, seed=41, saves primary.pt. Consistent with methodology.tex. ✓
- **trainer_errormapper.py**: ErrorMapperTrainer, class default epochs=200, lr=1e-3, seed=41. __main__ block uses epochs=3000 (matches methodology.tex). evaluate() called in __main__ with target_names missing "_error" suffix — minor display bug, values unaffected.
- **data_loader.py**: 50/30/10/10 split (train/error/val/test), seed 41. Min-max scaling on train split only, applied to all columns including targets. Saves scales.json. Splits are disjoint. ✓
- **error_data.py**: get_error_data() correctly computes |P-A| by running primary.pt on error_df and val_df, saves error_mapper_training.csv and error_mapper_val.csv. __main__ block has `np.concat` (should be `np.concatenate`) but it is dead code (only prints columns). get_error_dataloaders() correctly loads from the generated CSVs. ✓
- **Leakage check**: train_df, error_df, val_df, test_df are disjoint (50/30/10/10). Error mapper trains on error_df-derived errors. No leakage from test. ✓

### tests/gaussian_process/
- **gp_trainer.py**: Batched exact GP, RBF ARD, linear mean, float64, Adam lr=0.1, epochs=200 (class default). Best-epoch by val MSE. Loads Assisted NN error CSVs directly. Docstring says 500 epochs (stale; code and paper say 200). ✓
- **evaluator.py**: Correlation, MAE/RMSE, calibration computed correctly. Uses same primary.pt. ✓

### tests/ensemble_test/
- **main.py**: train_ensemble() default ensemble_size=10, lr=0.001, epochs=100, batch=32, patience=50, seed=42, 70/15/15 split. evaluation() computes Spearman/Pearson of variance vs abs error, MAE/RMSE, calibration slope/R^2. Matches paper. ✓
- **trainer.py**: EnsembleTrainer, per-member Adam, early stopping on val loss. ✓
- **data_processing.py**: 70/15/15 split, seed 42, min-max [0,1]. ✓
- **model.py**: Ensemble of VanillaNN. Default ensemble_size=10. ✓

---

## Blocking Issues (must fix before proceeding)

B1: **Calibration interpretation (C7) is unsupported**. "Flat slope = accuracy" is a post-hoc rationalization with no evidence. Must either remove this claim or provide evidence (reliability diagrams, ECE, sharpness diagrams).

B2: **No confidence intervals or significance testing** for correlation differences. GP vs Assisted NN differences are small on some targets; without statistical testing, "leads on 5/6" is descriptive only.

B3: **MAE/RMSE table invites cross-model comparison** despite the text saying not to. Either add prominent unit labels or present per-model only.

B4: **5-fold CV procedure undocumented**. Not in methodology.tex beyond one sentence, not found in code. Must describe (fold construction, stratification method, whether primary.pt is refit per fold) or remove claim.

B5: **Target normalization method not stated**. Methodology says "targets are normalized" but doesn't say how (min-max? z-score?). Affects reproducibility.

B6: **Ensemble comparison is confounded** (different split, different seed, different primary weights, different test-set size of 286 vs 190). Either run ensemble on the same split or clearly separate it from the GP/Assisted NN head-to-head. The single shared table implies comparability that doesn't exist.

---

## Major Issues

M1: **Novelty not clearly differentiated from Deshpande et al. (2025)**. That paper already combines GP with DNN for probabilistic surrogate modeling in nonlinear mechanics. The paper should more clearly articulate what is new (supervised error field learning on frozen MLP, head-to-head benchmark vs assisted NN and ensemble on compliant-mechanism FEA).

M2: **Error data construction (M3 from prior draft) is now verified**: error_data.py correctly computes |P-A|. However, the pipeline requires error_df.csv and val_df.csv to exist first (created by data_loader.py). This dependency order is not documented. The paper should mention that error CSVs are derived from primary.pt inferences.

M3: **Single seed per method** (41 for Assisted NN/GP, 42 for ensemble). No variance estimate across seeds. Listed as a threat in discussion.tex but not addressed.

---

## Minor Issues

m1: **gp_trainer.py docstring says 500 epochs** but code default and paper say 200. Stale docstring should be corrected.

m2: **trainer_errormapper.py __main__** calls evaluate() with target_names missing "_error" suffix. Minor display bug.

m3: **error_data.py __main__** uses `np.concat` (should be `np.concatenate`). Dead code but should be fixed.

m4: **P-values reported as 0** in assisted_nn_report.md (pearson_p = 0). Should report as <0.001.

m5: **Fontspec requires XeLaTeX/LuaLaTeX**. main.tex compiles with xelatex but not pdflatex. Should note in submission instructions.

m6: **decisions.md and results_interpretation.md say ensemble size = 5** while methodology.tex, discussion.tex, and code all say 10. External documents should be aligned.

---

## Path to Fix

1. Remove or support C7 calibration interpretation. Add reliability diagram or ECE; remove "flat slope = accuracy" claim unless evidenced.
2. Add bootstrap confidence intervals for Spearman/Pearson; add paired significance test (e.g., Steiger's Z) between GP and Assisted NN per target.
3. Add unit labels to MAE/RMSE table or present per-model only; emphasize non-comparability visually.
4. Document 5-fold CV procedure (fold construction, stratification on continuous features, whether primary.pt is refit per fold) or remove the claim.
5. State target normalization method explicitly (min-max? z-score? bounds?).
6. Either run ensemble on the same 948/569/190/190 split as GP/Assisted NN, or present ensemble results in a separate table clearly labeled as a different split.
7. Fix gp_trainer.py docstring (500 -> 200 epochs).
8. Fix error_data.py `np.concat` -> `np.concatenate`.
9. Fix trainer_errormapper.py evaluate() target_names suffix.
10. Align decisions.md and results_interpretation.md ensemble size (5 -> 10) to match methodology.tex, discussion.tex, and code.
11. Differentiate novelty from Deshpande et al. (2025) in related_work.tex and introduction.tex.
12. Report p-values as <0.001 instead of 0.

---

## What I Could Not Verify

- SHA256 verification of byte-identical primary.pt (claimed in decisions.md, not independently verified).
- Whether 5-fold CV code exists anywhere outside tests/ (not found in tests/).
- Whether ensemble was ever run with size=5 (decisions.md claims this; code default is 10; no evidence of a 5-member run).

---

## Sources

### Papers reviewed (full text)
- All LaTeX subparts under writings/latex/subparts/
- references.bib (10 citations)

### Code audited (read only)
- tests/assisted_nn/core/{models.py,train.py,trainer_errormapper.py}
- tests/assisted_nn/utils/{data_loader.py,error_data.py}
- tests/gaussian_process/src/gp_trainer.py
- tests/gaussian_process/utils/data_loader.py
- tests/ensemble_test/src/main.py
- tests/ensemble_test/core/{model.py,trainer.py}
- tests/ensemble_test/utils/data_processing.py

### Results files verified
- writings/results/{assisted_nn_report.md,gp_report.md,Ensemble-Variance-Error-Estimate.md,results_interpretation.md}
- tests/decisions.md

### External sources (web search)
- Drohmann & Carlberg (2015), ROMES method, SIAM/ASA J. UQ, DOI: 10.1137/140969841
- Trehan et al. (2017), arXiv:1701.03240, Error modeling for surrogates of dynamical systems
- Lakshminarayanan et al. (2017), NeurIPS 2017, Deep ensembles
- Deshpande et al. (2025), CMAME, arXiv:2407.10732, GP + DNN autoencoder for nonlinear mechanics
- Liu et al. (2020), NeurIPS 2020, SNGP
- Gopakumar et al. (2024), arXiv:2408.09881, Conformal prediction for surrogate UQ
- Barwey et al. (2023), arXiv:2311.07548, Interpretable error indication for GNN surrogates
- Li et al. (2023), PMLR v216, GP surrogate models for neural networks
- Chavare (2026), arXiv:2607.18294, Deep ensembles vs MC dropout on crash simulation