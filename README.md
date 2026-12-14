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

## Status

Repository reconstruction in progress. Original code is being recovered; where original code cannot be recovered, the implementation will be reconstructed from the documented methodology and labeled as a reconstructed implementation.

## Limitations

- The positive class is rare, so precision at practical contact volumes remains modest.
- TICDATA2000 reflects a specific market and period; transportability to current portfolios requires revalidation.

## Future Improvements

- Cost-sensitive threshold analysis using contact cost and policy margin
- Calibration assessment and isotonic/Platt scaling
- Gradient boosting benchmark with the same evaluation protocol
