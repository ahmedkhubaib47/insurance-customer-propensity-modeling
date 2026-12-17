# Insurance Customer Propensity Modeling

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS

## Abstract

This repository reconstructs a predictive risk modeling study of caravan insurance policy purchase on the public TICDATA2000 benchmark (5,822 training customers with 348 buyers; 4,000 evaluation customers with 238 buyers) and extends it from ranking accuracy to targeting decisions. Logistic regression, LASSO logistic regression, a spline GAM-style logistic model, and probability-averaging ensembles are compared on the untouched evaluation set: AUCs range from 0.7087 (LASSO at `lambda.1se`) to 0.7304 (three-model ensemble), and no pairwise AUC difference is statistically significant by paired DeLong tests. The LASSO at `lambda.min` captures 114 of 238 buyers in the top 800 customers (precision 14.25%, lift 2.39× over random selection) and is already well calibrated (calibration slope 0.936; 0.998 after Platt recalibration fitted only on cross-fitted training predictions). Profit curves under stated cost and margin scenarios show that the profit-maximizing targeting depth varies from 80 to nearly all 4,000 customers across plausible economics, so a fixed top-800 rule is defensible only for a narrow band of costs and margins. Bootstrap analysis puts top-800 captures at 114 with a 95% interval of 95–135, and recorded results from the original project are reported separately for comparison.

Classification project predicting which insurance customers are most likely to purchase a caravan insurance policy, built around a practical question: with a limited marketing budget, whom should the company contact first — and how many customers is it worth contacting at all?

The analysis goes beyond a single AUC number. It compares a logistic regression baseline, LASSO, a GAM-style spline logistic model and probability-averaging ensembles; checks whether the predicted probabilities are *calibrated* enough to price targeting decisions; converts rankings into profit curves under explicit cost/margin scenarios; and quantifies uncertainty with bootstrap resampling of both the evaluation metrics and the LASSO coefficients themselves.

## Research question and contribution

Direct marketing to an entire customer base is expensive and mostly wasted. A propensity model that ranks customers by purchase probability lets a firm concentrate a fixed contact budget on the customers most likely to convert. Two distinct questions follow:

1. **Ranking:** does the model order customers well (AUC, lift, captures at a fixed budget)?
2. **Decision:** given contact costs and policy margins, how deep should targeting go, and are the probabilities accurate enough to make that call (calibration, profit curves, cost-weighted thresholds)?

The contribution is to evaluate propensity models as decision tools rather than ranking devices alone: calibration, profit-maximizing targeting depth, cost-weighted thresholds, and bootstrap stability of both targeting metrics and LASSO coefficients are reported alongside AUC, with recalibrators fitted without access to evaluation outcomes.

## Dataset

TICDATA2000, the public Insurance Company Benchmark (COIL 2000) dataset hosted by the UCI Machine Learning Repository: 85 predictors (V1–V43 sociodemographic, V44–V85 product ownership, treated as numeric codes as in the original analysis) and a binary caravan-policy target.

| Split | Customers | Buyers | Base rate |
|---|---:|---:|---:|
| Training | 5,822 | 348 | 5.98% |
| Evaluation | 4,000 | 238 | 5.95% |

Raw files are downloaded on demand into `data/raw/` (git-ignored, not redistributed) by `scripts/download_data.R`; a 200-row sample is in `data/sample/`.

## Recorded Results

Results recorded from the original project, pending verification against the recovered original files:

| Metric | Value |
|---|---|
| Training observations | 5,822 |
| Evaluation observations | 4,000 |
| Actual positive customers (evaluation) | 238 |
| Positives captured in top 800 | 111 |
| Random-selection benchmark (top 800) | ≈ 42 |
| Variables selected by LASSO | 20 |
| External AUC 95% confidence interval | 0.6965–0.7615 |
| Paired DeLong p-value | 0.7505 |

Targeting the model's top 800 customers captures roughly 2.6× as many buyers as random selection of the same size on the recorded benchmark, which is the practical value of the ranking under a limited marketing budget. The random-selection figure is reproduced as recorded; the evaluation base rate implies 47.6 buyers rather than approximately 42, as discussed under "Comparison with the recorded results" below.

## Reconstruction Disclosure

This repository is a **reconstruction** of the original project from its documented methodology, run on the **real public TICDATA2000 benchmark data** downloaded from UCI. The training/evaluation sizes and positive counts match the recorded figures exactly. Original code recovery is still in progress; where original code cannot be recovered, this reconstruction stands in its place and is labeled as such. All numbers below come from actually running `scripts/run_analysis.R`; machine-readable outputs are in `results/`.

**Provenance, access, and licensing.** TICDATA2000 is the Insurance Company Benchmark (COIL 2000) dataset distributed by the UCI Machine Learning Repository. `scripts/download_data.R` fetches the public files into `data/raw/` (git-ignored, not redistributed here); a 200-row sample is in `data/sample/`. Users should consult the UCI Machine Learning Repository terms for the dataset before reuse and cite the benchmark as below.

## Methodology

**Models** (all fitted on the 5,822 training customers only):

- **Logistic regression** on standardized predictors (85 variables; coefficients interpretable as odds ratios per 1 SD).
- **LASSO logistic regression** (`glmnet`, α = 1), penalty chosen by 10-fold cross-validation maximizing AUC; both `lambda.min` (32 variables) and `lambda.1se` (13 variables) are reported.
- **Spline GAM logistic**: the LASSO-selected predictor set, with the 18 predictors having ≥ 8 distinct training values expanded in natural cubic spline bases (`splines::ns`, target df = 3) and the remaining 14 kept linear (69 parameters). Interior knots are placed at distinct interior quantiles because several ordinal predictors are so concentrated at one code that default quantile knots collide with the boundary. This relaxes the linearity-in-code assumption of the baseline where the data can support curvature.
- **Ensembles**: equal-weight averages of predicted probabilities (logistic + LASSO; and all three models). With only 348 training positives, learned stacking weights would themselves be noisy, so simple averaging is used deliberately.

**Evaluation protocol.** All headline metrics are on the untouched 4,000-customer evaluation set: ROC AUC with DeLong confidence intervals, paired DeLong tests between models, decile lift, top-800 captures, and proper scoring rules (Brier score, log-loss).

**Calibration.** Reliability diagrams (equal-count decile bins, observed vs predicted with binomial intervals), calibration intercept/slope, and two recalibrators — Platt scaling and isotonic regression via a from-scratch weighted pool-adjacent-violators (PAVA) implementation. Recalibrators are fitted **only** on 5-fold cross-fitted (out-of-fold) training predictions and then applied to evaluation predictions; evaluation outcomes never fit a calibrator. For the LASSO the penalty is fixed at the full-training `lambda.min` during cross-fitting, and the spline variable set is fixed from the full-training selection, so a small amount of selection optimism remains in the calibration fit (noted in Limitations).

**Targeting economics.** Profit curves contact customers in descending probability order. Two curves are reported per scenario: *expected* (ex-ante) profit, Σ(pᵢ·margin − cost) using Platt-recalibrated LASSO probabilities, which is the curve available when the decision is made; and *realized* (ex-post) profit using actual evaluation buyers. The marginal rule is to keep contacting while p > cost/margin. Contact cost and margin are **stated assumptions, not estimates**, so results are given across a sensitivity grid (cost ∈ {1, 2.5, 5, 10, 25} × margin ∈ {50, 100, 250}) plus four headline scenarios, each compared with the fixed top-800 rule.

**Bootstrap stability.** (i) Evaluation-set bootstrap (B = 2,000, scores fixed) for top-decile lift and top-800 captures — this conditions on the fitted model. (ii) Training-set bootstrap refits of the LASSO (B = 200) at fixed `lambda.min`, giving variable inclusion frequencies and sign stability; fixing λ isolates selection/coefficient variability from penalty-selection variability.

**Threshold analysis.** Precision/recall/F1 and error cost across probability thresholds (Platt-recalibrated LASSO probabilities), with cost-weighted threshold choice under explicit false-positive/false-negative costs. For calibrated probabilities the decision-theoretic threshold is c_FP/(c_FP + c_FN), which equals cost/margin in the profit formulation — the two views are shown to agree.

## Results

### Model comparison (evaluation set, 4,000 customers, 238 buyers)

| Model | AUC | AUC 95% CI | Brier | Log-loss | Top-800 captures | Precision@800 | Recall@800 |
|---|---:|---|---:|---:|---:|---:|---:|
| Logistic (85 vars) | 0.7189 | 0.6853–0.7526 | 0.05395 | 0.2149 | 116 | 14.50% | 48.7% |
| LASSO lambda.min (32 vars) | 0.7242 | 0.6904–0.7581 | 0.05336 | 0.2066 | 114 | 14.25% | 47.9% |
| LASSO lambda.1se (13 vars) | 0.7087 | 0.6737–0.7438 | 0.05380 | 0.2097 | 111 | 13.88% | 46.6% |
| Spline GAM (69 params) | 0.7220 | 0.6900–0.7540 | 0.05484 | 0.2119 | 110 | 13.75% | 46.2% |
| Ensemble: logistic + LASSO | 0.7259 | 0.6925–0.7593 | 0.05343 | 0.2067 | 115 | 14.38% | 48.3% |
| Ensemble: all three | 0.7304 | 0.6978–0.7630 | 0.05360 | 0.2066 | 114 | 14.25% | 47.9% |

Paired DeLong tests: LASSO vs logistic p = 0.4955; spline vs LASSO p = 0.8009; logistic+LASSO ensemble vs LASSO p = 0.6029 and vs logistic p = 0.1890; three-model ensemble vs LASSO p = 0.1044. **No AUC difference is statistically significant** — with 238 evaluation positives, differences of ±0.01 AUC are well within noise. The three-model ensemble has the best point-estimate AUC (0.7304) and the LASSO the best Brier score; the spline model matches the LASSO's ranking but is visibly overfit in probability terms (see calibration), which the ensemble averaging partly offsets. Model choice here should rest on parsimony, calibration and stability rather than on chasing the largest AUC point estimate.

The LASSO's top score decile responds at 19.0% (lift 3.19× the 5.95% base rate) and the top two deciles — the top 800 — contain 114 of 238 buyers (47.9% recall, 2.39× lift over random selection, which would capture ≈ 47.6). The largest LASSO coefficients are product-ownership variables (V82, V81, V85, V83), consistent with caravan ownership clustering with other policy holdings.

![ROC curves](results/figures/roc_curves.png)
![Decile lift and cumulative gains](results/figures/lift_and_gains.png)

### Calibration

| Model | Variant | Brier | Log-loss | Calibration intercept | Calibration slope |
|---|---|---:|---:|---:|---:|
| Logistic | Raw | 0.05395 | 0.2149 | −0.879 | 0.632 |
| Logistic | Platt | 0.05424 | 0.2134 | 2.050 | 1.783 |
| Logistic | Isotonic | 0.05353 | 0.2071 | −0.085 | 0.965 |
| LASSO | Raw | 0.05336 | 0.2066 | −0.148 | 0.936 |
| LASSO | Platt | 0.05334 | 0.2065 | 0.006 | 0.998 |
| LASSO | Isotonic | 0.05328 | 0.2065 | −0.214 | 0.909 |
| Spline GAM | Raw | 0.05484 | 0.2119 | −0.841 | 0.651 |
| Spline GAM | Platt | 0.05381 | 0.2078 | 0.125 | 1.054 |
| Spline GAM | Isotonic | 0.05391 | 0.2088 | −0.434 | 0.826 |

Perfect calibration is intercept 0, slope 1. The LASSO is already close (slope 0.936); Platt scaling brings the slope to 0.998 with a marginal Brier improvement, and isotonic regression gives the best LASSO Brier score (0.05328). The unpenalized logistic and spline models are over-confident (slopes 0.63 and 0.65 — predictions too extreme, the classic signature of overfitting 85 and 69 parameters to 348 positives). Recalibration mostly repairs this, but not uniformly: Platt scaling fitted on cross-fitted logistic predictions *over-shrinks* when applied to the full model's evaluation probabilities (post-Platt slope 1.78, Brier slightly worse than raw, though log-loss improves), whereas isotonic regression transfers robustly for the logistic model (Brier 0.05353, slope 0.965). The practical lesson is that recalibration fitted out-of-fold is not guaranteed to transfer when the final model is fitted on more data than each cross-fitting fold — it should be validated, not assumed. For the decision analysis below, Platt-recalibrated LASSO probabilities are used, where the correction is small and well-behaved.

![Reliability diagrams](results/figures/calibration_reliability.png)

### Profit curves and targeting depth

Headline scenarios (assumed economics; expected profit uses recalibrated probabilities, realized profit uses actual buyers):

| Scenario | Break-even p | Profit-max depth (expected) | Expected profit | Realized profit at that depth | Buyers captured | Realized profit, top-800 rule |
|---|---:|---:|---:|---:|---:|---:|
| Cheap contact (cost 1, margin 100) | 0.01 | 3,967 | 19,578 | 19,733 | 237 | 10,600 |
| Base case (cost 5, margin 100) | 0.05 | 1,729 | 8,624 | 8,855 | 175 | 7,400 |
| High margin (cost 5, margin 250) | 0.02 | 3,311 | 39,721 | 39,445 | 224 | 24,500 |
| Expensive / low margin (cost 10, margin 50) | 0.20 | 80 | 292 | 450 | 25 | −2,300 |

The fixed top-800 rule is only sensible for a narrow band of economics. In the base case the expected-profit-maximizing depth is 1,729 customers (contact everyone with p > 0.05), worth 8,855 realized vs 7,400 for top-800; with cheap contact or high margins, targeting nearly everyone is optimal and top-800 leaves most of the profit unclaimed; with expensive contact and low margin, only the top 80 should be contacted and the top-800 rule *loses* 2,300. Across the full 15-scenario sensitivity grid (`results/profit_scenarios.csv`), optimal depth ranges from 5 customers (cost 25, margin 50) to all 4,000 (cost 1, margin 250), and expected and realized profit at the chosen depth track each other closely — evidence that the recalibrated probabilities are accurate enough for depth decisions, even though any single scenario's profit level depends entirely on the assumed cost and margin. Under base-case economics, random selection of 800 customers would earn 760 vs the model's 7,400.

![Profit curves](results/figures/profit_curves.png)

### Bootstrap stability

Evaluation-set bootstrap (B = 2,000, LASSO scores fixed):

| Metric | Estimate | 95% percentile CI | Bootstrap SE |
|---|---:|---|---:|
| Top-decile lift | 3.19 | 2.66–3.80 | 0.29 |
| Top-decile response rate | 19.0% | 15.0%–23.5% | 2.1 pp |
| Top-800 captures | 114 | 95–135 | 10.0 |
| Precision@800 | 14.25% | 11.9%–16.9% | 1.2 pp |
| Lift@800 | 2.39 | 2.10–2.72 | 0.16 |

The targeting signal is well supported (lift CIs exclude 1 by a wide margin), but the exact capture count is uncertain to roughly ±20 buyers; differences of a few captures between models (110–116 across the models above) are not distinguishable against this backdrop.

LASSO coefficient stability (B = 200 training bootstrap refits at fixed `lambda.min`): only 6 of 85 variables are selected in ≥ 90% of refits (V47 and V59 in 100%, V21 99.5%, V82 96.5%, V44 93%, V41 90.5%), 27 variables reach ≥ 50% inclusion, and 6 of the 32 full-sample-selected variables fall below 50% inclusion — the tail of the selected set is genuinely unstable and should not be over-interpreted variable-by-variable. Sign stability is high where it matters: every variable included at least half the time keeps its full-sample sign in ≥ 95.7% of inclusions. Full table in `results/coefficient_stability.csv`.

![Bootstrap targeting distributions](results/figures/bootstrap_stability.png)
![LASSO variable stability](results/figures/coefficient_stability.png)

### Threshold analysis

With false-positive cost 5 (a wasted contact) and false-negative cost 95 (forgone net margin at margin 100), the decision-theoretic threshold is 5/(5+95) = 0.05 — exactly the profit break-even probability. At t = 0.05, 1,729 customers are targeted with precision 10.1%, recall 73.5% and F1 0.178. The empirical cost minimum on the evaluation set is nearby (t = 0.048, 1,816 targeted), confirming the theoretical rule is well calibrated to the realized trade-off. By contrast, maximizing F1 would choose t = 0.13 (341 targeted, precision 20.8%, recall 29.8%, F1 0.245) — a far more conservative policy that is optimal for neither profit nor error cost under these economics. F1 treats precision and recall symmetrically; the business problem does not. Under a conservative false-negative cost (FP = 5, FN = 20) the theoretical threshold rises to 0.20 (80 targeted, precision 31.3%, recall 10.5%); under cheap contact (FP = 1, FN = 95) it falls to ≈ 0.010, targeting essentially everyone.

![Threshold metrics](results/figures/threshold_metrics.png)

### Comparison with the recorded results

The reconstruction broadly corroborates the recorded figures without reproducing them exactly, which is expected: the original preprocessing, penalty-selection rule and random folds are not available.

- Evaluation positives (238) match exactly, confirming the same public evaluation set.
- Top-800 capture is 114 (LASSO) vs the recorded 111 — close, and the logistic baseline captures 116 while LASSO at `lambda.1se` captures exactly 111, so small ranking differences move this count by a few customers. The bootstrap CI for captures (95–135) comfortably contains the recorded value.
- The recorded AUC interval 0.6965–0.7615 overlaps the reconstruction's LASSO interval 0.6904–0.7581 almost entirely.
- The recorded DeLong p-value (0.7505) and the reconstruction's (0.4955) agree on the conclusion: no significant AUC difference between models.
- LASSO variable count differs (32 at lambda.min, 13 at lambda.1se, vs 20 recorded), consistent with a different penalty-selection rule or fold split in the original; 20 lies between the two standard rules.
- The random-selection benchmark computed from the evaluation base rate is 800 × 238/4000 = 47.6 buyers, rather than the recorded ≈42; the recorded figure may have used a different base rate or rounding.

## Interpretation

For deployment under base-case-like economics, the defensible choice is the LASSO (or the logistic+LASSO ensemble, whose AUC is slightly higher at no calibration cost) with Platt-recalibrated probabilities and a targeting depth set by the cost/margin break-even probability rather than a fixed headcount. The spline GAM shows that relaxing linearity buys no ranking improvement on these ordinal codes and costs calibration unless recalibrated; the ensemble's AUC advantage is within noise. The dominant uncertainties are not model choice but the economics assumptions (optimal depth swings from 80 to ~4,000 across plausible scenarios) and sampling variation in captures (±20 buyers).

## Limitations

- The positive class is rare (5.95%), so precision at practical contact volumes remains modest (14.25% at top-800) and AUC differences between reasonable models are not resolvable with 238 evaluation positives.
- TICDATA2000 reflects a specific market and period; transportability to current portfolios requires revalidation. Predictors are anonymized ordinal codes treated as numeric, as in the original analysis; no causal interpretation is warranted.
- Calibration cross-fitting fixes the LASSO penalty and spline variable set from the full training data, so recalibrator fitting retains slight selection optimism. The logistic Platt result shows recalibration can also fail to transfer from cross-fitted to full-model predictions.
- Evaluation-set bootstrap conditions on the fitted model; it does not capture model-refitting variability in the targeting metrics. Coefficient stability fixes λ, excluding penalty-selection variability.
- Profit and threshold results depend entirely on assumed contact costs and margins, which are illustrative scenarios, not estimates from the benchmark data. Realized profits are ex-post on one evaluation set.
- The spline model is unpenalized; a penalized GAM (e.g. ridge on spline bases) or gradient-boosting benchmark under the same protocol would be natural extensions.

## Reproducibility

```bash
Rscript scripts/download_data.R  # fetch public data into data/raw/
Rscript tests/run_tests.R        # 60 checks (see below)
Rscript scripts/run_analysis.R   # models, calibration, profit, bootstrap,
                                 # thresholds, figures, results tables
```

Requires R (>= 4.0) with the `glmnet`, `pROC` and `jsonlite` packages (see `DESCRIPTION`); `splines` ships with R. Figures use base R graphics (PNG + SVG). The full analysis takes roughly 1–2 minutes on a single core, dominated by LASSO cross-validation and the B = 200 coefficient-stability refits; all seeds are fixed, so outputs are reproducible. Session information from the run that produced the results reported here is in `results/session_info.txt`.

The test suite (60 checks, all passing) covers data dimensions and positive counts, model probability validity, PAVA/isotonic correctness on known examples, Platt and isotonic recalibration improving proper scores on simulated miscalibrated data, profit-curve arithmetic on toy data, threshold metrics on toy confusion counts, bootstrap CIs containing point estimates, ensemble probability bounds, and real-data performance sanity checks.

## Repository structure

```
R/
  data.R           TICDATA2000 download, loading, validation
  modeling.R       Logistic baseline, LASSO, probability ensembles
  spline_model.R   GAM-style spline logistic model (robust knot placement)
  evaluation.R     AUC/DeLong, top-k, decile lift, targeting economics
  calibration.R    Reliability bins, PAVA isotonic, Platt scaling,
                   cross-fitted recalibration, proper scoring rules
  profit.R         Profit curves, optimal depth, cost/margin sensitivity
  bootstrap.R      Targeting-metric bootstrap, LASSO coefficient stability
  thresholds.R     Precision/recall/F1, cost-weighted threshold choice
scripts/
  download_data.R  Fetch the public benchmark files
  run_analysis.R   Full pipeline: models -> results/ tables and figures
tests/
  run_tests.R      Plain-R test suite (no testthat dependency)
results/
  summary.json                 All headline outputs, machine-readable
  model_comparison.csv         AUC/Brier/log-loss/top-800 per model
  calibration_report.csv       Raw vs Platt vs isotonic per model
  calibration_bins.csv         Reliability-diagram bin data
  profit_scenarios.csv         15-scenario cost/margin sensitivity grid
  profit_headline_scenarios.csv
  bootstrap_targeting.csv      Bootstrap CIs for targeting metrics
  coefficient_stability.csv    Inclusion frequency / sign stability, 85 vars
  threshold_metrics.csv        Precision/recall/F1/cost by threshold
  threshold_summary.csv        Cost-weighted threshold choices
  decile_lift.csv
  figures/                     PNG + SVG (ROC, lift/gains, coefficients,
                               CV, reliability, profit, bootstrap,
                               stability, thresholds)
  session_info.txt
data/sample/       200-row sample of the training data
```

Environment and seeds: results were generated with R 4.3.3 (see `results/session_info.txt`); dependencies are declared in `DESCRIPTION` (`glmnet`, `pROC`, `jsonlite`, and `splines`, which ships with R). The analysis seed is fixed at 20261214 in `scripts/run_analysis.R`, so rerunning the commands above from the repository root (after the one-time data download) regenerates the tables, figures, and `results/summary.json`.

## Status

Reconstructed implementation complete and tested on the real public benchmark data, as labeled above, including calibration, profit-curve, bootstrap-stability, spline-GAM, ensemble and threshold analyses. Original code recovery is still in progress; where original code cannot be recovered, this reconstruction from the documented methodology stands in its place and is labeled as such.

## Future improvements

- Penalized GAM / gradient-boosting benchmark under the same evaluation and calibration protocol
- Nested cross-validation for penalty and variable selection inside calibration cross-fitting
- Uplift modeling if a randomized contact experiment becomes available (propensity to buy ≠ incremental effect of contact)

## References

- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics*, 44(3), 837–845.
- Dua, D., and Graff, C. (2019). UCI Machine Learning Repository. University of California, Irvine, School of Information and Computer Sciences.
- Hastie, T., Tibshirani, R., and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*. MIT Press.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58(1), 267–288.
- van der Putten, P., and van Someren, M. (Eds.). (2000). *CoIL Challenge 2000: The Insurance Company Case*. Sentient Machine Research, Amsterdam. (Source of the TICDATA2000 benchmark.)
- Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 694–699. (Isotonic calibration.)

## Citation

If you use this work, please cite it as:

> Khubaib, A. (2026). *Insurance Customer Propensity Modeling* (Version 0.2.0) [Software]. Reconstructed implementation; see the status and limitations sections above for data provenance and scope.

```bibtex
@misc{khubaib2026insurancepropensity,
  author  = {Khubaib, Ahmed},
  title   = {Insurance Customer Propensity Modeling},
  year    = {2026},
  version = {0.2.0},
  note    = {Reconstructed implementation; see README for data provenance and scope}
}
```

Machine-readable citation metadata are in [`CITATION.cff`](CITATION.cff).

## Author

Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS
