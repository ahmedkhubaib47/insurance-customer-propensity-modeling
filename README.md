# Insurance Customer Propensity Modeling

Classification project predicting which insurance customers are most likely to purchase a caravan insurance policy, built around a practical question: with a limited marketing budget, whom should the company contact first?

## Problem

Direct marketing to an entire customer base is expensive and mostly wasted. A propensity model that ranks customers by purchase probability lets a firm concentrate a fixed contact budget on the customers most likely to convert.

## Dataset

TICDATA2000, a public benchmark dataset of insurance customer characteristics and caravan policy ownership.

## Methodology

- Logistic regression baseline
- LASSO regularization and variable selection
- ROC-AUC evaluation with confidence intervals
- Paired DeLong testing for model comparison
- Customer ranking, lift analysis and model interpretability
- Top-800 selection strategy under a fixed contact budget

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

Targeting the model's top 800 customers captures roughly 2.6× as many buyers as random selection of the same size, which is the practical value of the ranking under a limited marketing budget.

## Reconstruction Results

The reconstructed implementation was run on the **real public TICDATA2000
benchmark data** downloaded from the UCI Machine Learning Repository
(5,822 training customers with 348 positives; 4,000 evaluation customers
with 238 positives — matching the recorded counts exactly). A logistic
regression baseline (standardised predictors) was compared with LASSO
logistic regression (`glmnet`, penalty chosen by 10-fold cross-validation
maximising AUC).

| Metric | Logistic | LASSO (lambda.min) | LASSO (lambda.1se) |
|---|---|---|---|
| Variables used | 85 | 32 | 13 |
| Evaluation AUC | 0.7189 | 0.7242 | 0.7087 |
| AUC 95% CI (DeLong) | 0.6853–0.7526 | 0.6904–0.7581 | 0.6737–0.7438 |
| Buyers captured in top 800 | 116 | 114 | — |
| Precision at 800 | 14.5% | 14.25% | — |
| Brier score | 0.0539 | 0.0534 | — |

The paired DeLong test of LASSO vs logistic gives p = 0.4955: the LASSO's
AUC advantage is well within noise, so the sparser model is preferred on
parsimony and stability grounds rather than proven superiority. The top
score decile responds at 19.0% (lift 3.19× the 5.95% base rate), and the
top 800 customers contain 114 of 238 buyers (47.9% recall) at 2.39× lift
over random selection. Under illustrative economics (contact cost 5,
margin 100 per policy — assumptions, not estimates), top-800 targeting
earns an expected 7,400 vs 760 for random selection of 800 customers; the
break-even precision is 5%, below the achieved 14.25%. Full outputs are in
`results/summary.json`, with figures in `results/figures/`.

### Comparison with the recorded results

The reconstruction broadly corroborates the recorded figures without
reproducing them exactly, which is expected: the original preprocessing,
penalty-selection rule and random folds are not available.

- Evaluation positives (238) match exactly, confirming the same public
  evaluation set.
- Top-800 capture is 114 (LASSO) vs the recorded 111 — close, and the
  logistic baseline captures 116, so small ranking differences move this
  count by a few customers.
- The recorded AUC interval 0.6965–0.7615 overlaps the reconstruction's
  LASSO interval 0.6904–0.7581 almost entirely.
- The recorded DeLong p-value (0.7505) and the reconstruction's (0.4955)
  agree on the conclusion: no significant AUC difference between models.
- LASSO variable count differs (32 at lambda.min, 13 at lambda.1se, vs 20
  recorded), consistent with a different penalty-selection rule or fold
  split in the original; 20 lies between the two standard rules.
- The random-selection benchmark computed from the evaluation base rate is
  800 × 238/4000 = 47.6 buyers, rather than the recorded ≈42; the
  recorded figure may have used a different base rate or rounding.

## Reproducing

```bash
Rscript scripts/download_data.R  # fetch public data into data/raw/
Rscript tests/run_tests.R        # 15 checks
Rscript scripts/run_analysis.R   # models, evaluation, figures, summary
```

Requires R (>= 4.0) with the `glmnet`, `pROC` and `jsonlite` packages (see
`DESCRIPTION`). Raw benchmark files are downloaded on demand and are not
redistributed in this repository. Figures use base R graphics (PNG + SVG).

## Status

Reconstructed implementation complete and tested on the real public
benchmark data, as labelled above. Original code recovery is still in
progress; where original code cannot be recovered, this reconstruction from
the documented methodology stands in its place and is labelled as such.

## Limitations

- The positive class is rare, so precision at practical contact volumes remains modest.
- TICDATA2000 reflects a specific market and period; transportability to current portfolios requires revalidation.

## Future Improvements

- Cost-sensitive threshold analysis using contact cost and policy margin
- Calibration assessment and isotonic/Platt scaling
- Gradient boosting benchmark with the same evaluation protocol
