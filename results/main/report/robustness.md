# Robustness checks

## 1. RQ3 by classifier (Spearman rho, bootstrap 95% CI over generators)

| Dataset | RF | LR | XGB |
|---|---|---|---|
| adult | 0.50 [-0.35, 0.99] | 0.61 [-0.06, 0.97]* | 0.73 [0.14, 0.95]* |
| compas | 0.83 [0.43, 0.96]* | 0.35 [-0.44, 0.87] | 0.48 [-0.31, 0.99] |
| law_school | 0.02 [-0.76, 0.83] | -0.23 [-0.72, 0.52] | 0.09 [-0.70, 0.90] |
| trung_dropout | 0.75 [0.18, 1.00]* | 0.85 [0.35, 1.00]* | 0.71 [0.09, 0.97]* |
| trung_oulad | 0.93 [0.69, 0.99]* | 0.51 [-0.33, 0.84] | 0.69 [0.08, 0.92]* |
| trung_performance | 0.80 [0.28, 1.00]* | 0.80 [0.34, 0.98]* | 0.78 [0.20, 0.97]* |
| pooled | 0.66 [0.44, 0.80]* | 0.33 [0.07, 0.56]* | 0.61 [0.39, 0.79]* |

\* p < 0.05.

## 2. Erasure ratio with a minimum real group size

Skipped: no groups_fidelity.csv files in the run folders.

## 3. Uninformative cut-off (no signal = keeps < X% of real AUROC above chance)

| Method | 10% | 20% (used) | 30% |
|---|---|---|---|
| TABFAIRGAN_FAIR | 63% | 65% | 67% |
| TABFAIRGAN | 20% | 20% | 20% |
| GAUSSIAN_COPULA | 17% | 18% | 47% |
| COPULA_GAN | 10% | 13% | 17% |
| CTGAN | 10% | 12% | 15% |
| BAYES_NET | 2% | 3% | 12% |
| NFLOW | 3% | 3% | 7% |
| RTVAE | 2% | 2% | 5% |
| ARF | 0% | 0% | 0% |
| BOOTSTRAP | 0% | 0% | 0% |
| TABDDPM | 0% | 0% | 0% |
| TVAE | 0% | 0% | 0% |
| **Pooled RQ3 rho (RF)** | 0.66 | 0.66 | 0.64 |
