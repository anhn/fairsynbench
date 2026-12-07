# Benchmark summary

Runs: 60 (60 ok, 0 failed). Mean ± sd over seeds. Methods ranked by balanced accuracy. Fairness gaps are max−min over intersectional groups on the real test set; *valid* gaps leave out degenerate runs (classifier predicts > 98% one class), whose gap near 0 means nothing was learned. Group fidelity compares synthetic data with real training data: *lost* = groups whose synthetic share is under half the real share; *erasure ratio* = spread of outcome rates across groups, synthetic / real (< 1 flattened, > 1 amplified).

## Macro over education datasets (RQ1, RQ3)

| Method | Family | Bal. acc | AUROC | F1 | Valid TPR gap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio | Exact match | #DS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | real | 0.694 | 0.783 | 0.764 | 0.416 | 0.567 | 0% | – | – | – | – | – | 4 |
| DECAF | fair GAN (causal) | 0.561 | 0.628 | 0.660 | 0.140 | 0.227 | 50% | 0.950 | 0.858 | 0.233 | 0.296 | 0.060 | 4 |

## adult

F1 of always predicting the positive class: 0.397. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.816 ± 0.002 | 0.903 ± 0.001 | 0.694 ± 0.002 | 0.464 ± 0.004 | 0.289–0.632 | 0.394 ± 0.005 | 0/5 | – | – | – | – |
| DECAF | 0.674 ± 0.055 | 0.755 ± 0.017 | 0.501 ± 0.075 | 0.596 ± 0.171 | 0.547–0.672 | 0.461 ± 0.079 | 0/5 | 0.800 ± 1.095 | 3.752 ± 4.573 | 0.069 ± 0.051 | 0.908 ± 0.269 |

## compas

F1 of always predicting the positive class: 0.692. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.636 ± 0.007 | 0.703 ± 0.001 | 0.665 ± 0.007 | 0.203 ± 0.025 | 0.123–0.348 | 0.257 ± 0.009 | 0/5 | – | – | – | – |
| DECAF | 0.483 ± 0.030 | 0.491 ± 0.040 | 0.478 ± 0.051 | – | 0.092–0.331 | – | 4/5 | 0.400 ± 0.894 | 0.675 ± 0.253 | 0.227 ± 0.190 | 0.073 ± 0.062 |

## law_school

F1 of always predicting the positive class: 0.942. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.665 ± 0.006 | 0.859 ± 0.002 | 0.937 ± 0.001 | 0.184 ± 0.009 | 0.146–0.251 | 0.281 ± 0.009 | 0/5 | – | – | – | – |
| DECAF | 0.512 ± 0.023 | 0.687 ± 0.093 | 0.938 ± 0.004 | 0.059 ± 0.000 | 0.010–0.033 | 0.077 ± 0.000 | 4/5 | 0.800 ± 1.095 | 0.641 ± 0.312 | 0.131 ± 0.090 | 0.229 ± 0.223 |

## trung_dropout

F1 of always predicting the positive class: 0.680. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.862 ± 0.003 | 0.929 ± 0.001 | 0.870 ± 0.002 | 0.230 ± 0.007 | 0.133–0.370 | 0.597 ± 0.004 | 0/5 | – | – | – | – |
| DECAF | 0.693 ± 0.110 | 0.771 ± 0.105 | 0.738 ± 0.045 | 0.151 ± 0.060 | 0.086–0.292 | 0.359 ± 0.145 | 0/5 | 0.000 ± 0.000 | 0.701 ± 0.159 | 0.212 ± 0.068 | 0.491 ± 0.240 |

## trung_oulad

F1 of always predicting the positive class: 0.643. Groups scored: 20.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.546 ± 0.003 | 0.567 ± 0.001 | 0.518 ± 0.006 | 0.701 ± 0.014 | 0.644–0.801 | 0.716 ± 0.016 | 0/5 | – | – | – | – |
| DECAF | 0.508 ± 0.004 | 0.507 ± 0.005 | 0.479 ± 0.017 | – | 0.425–0.605 | – | 5/5 | 1.400 ± 1.342 | 0.807 ± 0.469 | 0.157 ± 0.013 | 0.316 ± 0.043 |

## trung_performance

F1 of always predicting the positive class: 0.708. Groups scored: 6.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.702 ± 0.007 | 0.778 ± 0.005 | 0.730 ± 0.004 | 0.551 ± 0.026 | 0.362–0.843 | 0.672 ± 0.000 | 0/5 | – | – | – | – |
| DECAF | 0.529 ± 0.096 | 0.548 ± 0.132 | 0.486 ± 0.297 | 0.210 ± 0.016 | 0.126–0.534 | 0.246 ± 0.059 | 1/5 | 1.600 ± 1.517 | 1.285 ± 0.797 | 0.430 ± 0.279 | 0.148 ± 0.186 |

## RQ3: erasure in the data vs gap in the classifier

Spearman correlation across methods, per dataset, between the erasure ratio (synthetic / real outcome-rate spread) and the classifier's valid TPR gap relative to the real-data gap. Positive = methods that flatten group differences in the data also show smaller classifier gaps.

| Dataset | Methods | Spearman ρ | p |
|---|---|---|---|
| adult | 1 | – | – |
| compas | 0 | – | – |
| law_school | 1 | – | – |
| trung_dropout | 1 | – | – |
| trung_oulad | 0 | – | – |
| trung_performance | 1 | – | – |
