# Benchmark summary

Runs: 125 (125 ok, 0 failed). Mean ± sd over seeds. Methods ranked by balanced accuracy. Fairness gaps are max−min over intersectional groups on the real test set; *valid* gaps leave out degenerate runs (classifier predicts > 98% one class), whose gap near 0 means nothing was learned. Group fidelity compares synthetic data with real training data: *lost* = groups whose synthetic share is under half the real share; *erasure ratio* = spread of outcome rates across groups, synthetic / real (< 1 flattened, > 1 amplified).

## Macro over education datasets (RQ1, RQ3)

| Method | Family | Bal. acc | AUROC | F1 | Valid TPR gap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio | Exact match | #DS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | real | 0.701 | 0.792 | 0.771 | 0.444 | 0.571 | 0% | – | – | – | – | – | 4 |
| LLM_EXT | LLM | 0.678 | 0.746 | 0.713 | 0.507 | 0.605 | 0% | 0.000 | 0.635 | 0.371 | 2.494 | 0.193 | 4 |
| LLM_EXT_FAIR | LLM (fair prompt) | 0.676 | 0.740 | 0.716 | 0.581 | 0.653 | 0% | 0.000 | 0.877 | 0.349 | 2.250 | 0.202 | 4 |
| LLM_EPIC | LLM (group-balanced) | 0.666 | 0.721 | 0.674 | 0.510 | 0.621 | 5% | 0.200 | 0.387 | 0.205 | 1.548 | 0.204 | 4 |
| LLM_NOSEM | LLM (no label meaning) | 0.650 | 0.715 | 0.676 | 0.415 | 0.564 | 25% | 0.000 | 0.524 | 0.243 | 1.608 | 0.177 | 4 |

## compas

F1 of always predicting the positive class: 0.692. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM_EPIC | 0.675 ± 0.007 | 0.709 ± 0.011 | 0.731 ± 0.007 | 0.234 ± 0.049 | 0.163–0.321 | 0.319 ± 0.049 | 0/5 | 0.000 ± 0.000 | 0.273 ± 0.154 | 0.116 ± 0.045 | 1.336 ± 0.597 |
| LLM_EXT | 0.668 ± 0.003 | 0.725 ± 0.003 | 0.724 ± 0.004 | 0.214 ± 0.017 | 0.135–0.310 | 0.312 ± 0.019 | 0/5 | 0.000 ± 0.000 | 0.341 ± 0.014 | 0.245 ± 0.010 | 3.052 ± 0.018 |
| LLM_EXT_FAIR | 0.666 ± 0.006 | 0.719 ± 0.002 | 0.720 ± 0.003 | 0.159 ± 0.040 | 0.086–0.268 | 0.262 ± 0.028 | 0/5 | 0.000 ± 0.000 | 0.420 ± 0.012 | 0.217 ± 0.010 | 2.649 ± 0.069 |
| REAL_BASELINE | 0.636 ± 0.007 | 0.703 ± 0.001 | 0.665 ± 0.007 | 0.203 ± 0.025 | 0.123–0.348 | 0.257 ± 0.009 | 0/5 | – | – | – | – |
| LLM_NOSEM | 0.339 ± 0.009 | 0.298 ± 0.012 | 0.284 ± 0.006 | – | 0.330–0.500 | – | 5/5 | 0.000 ± 0.000 | 0.251 ± 0.023 | 0.533 ± 0.013 | 3.267 ± 0.089 |

## law_school

F1 of always predicting the positive class: 0.942. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLM_EXT_FAIR | 0.732 ± 0.007 | 0.837 ± 0.004 | 0.910 ± 0.001 | 0.248 ± 0.014 | 0.204–0.327 | 0.324 ± 0.010 | 0/5 | 0.000 ± 0.000 | 0.793 ± 0.015 | 0.209 ± 0.022 | 1.795 ± 0.096 |
| LLM_EXT | 0.731 ± 0.010 | 0.841 ± 0.004 | 0.915 ± 0.004 | 0.240 ± 0.019 | 0.202–0.319 | 0.324 ± 0.016 | 0/5 | 0.000 ± 0.000 | 1.140 ± 0.031 | 0.303 ± 0.005 | 2.337 ± 0.023 |
| LLM_NOSEM | 0.724 ± 0.010 | 0.841 ± 0.004 | 0.917 ± 0.003 | 0.251 ± 0.012 | 0.208–0.326 | 0.339 ± 0.009 | 0/5 | 0.000 ± 0.000 | 0.901 ± 0.054 | 0.255 ± 0.020 | 2.042 ± 0.127 |
| LLM_EPIC | 0.723 ± 0.008 | 0.810 ± 0.005 | 0.873 ± 0.003 | 0.324 ± 0.048 | 0.276–0.410 | 0.391 ± 0.038 | 0/5 | 0.000 ± 0.000 | 0.229 ± 0.089 | 0.110 ± 0.064 | 0.965 ± 0.337 |
| REAL_BASELINE | 0.677 ± 0.006 | 0.871 ± 0.002 | 0.937 ± 0.001 | 0.197 ± 0.007 | 0.161–0.265 | 0.303 ± 0.009 | 0/5 | – | – | – | – |

## trung_dropout

F1 of always predicting the positive class: 0.680. Groups scored: 4.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.862 ± 0.003 | 0.929 ± 0.001 | 0.870 ± 0.002 | 0.230 ± 0.007 | 0.133–0.370 | 0.597 ± 0.004 | 0/5 | – | – | – | – |
| LLM_EPIC | 0.820 ± 0.005 | 0.892 ± 0.002 | 0.824 ± 0.008 | 0.193 ± 0.047 | 0.110–0.325 | 0.553 ± 0.033 | 0/5 | 0.000 ± 0.000 | 0.302 ± 0.096 | 0.113 ± 0.033 | 1.172 ± 0.125 |
| LLM_NOSEM | 0.808 ± 0.007 | 0.884 ± 0.003 | 0.819 ± 0.008 | 0.157 ± 0.031 | 0.079–0.295 | 0.520 ± 0.022 | 0/5 | 0.000 ± 0.000 | 0.375 ± 0.056 | 0.198 ± 0.013 | 1.465 ± 0.061 |
| LLM_EXT_FAIR | 0.808 ± 0.010 | 0.885 ± 0.005 | 0.824 ± 0.012 | 0.160 ± 0.030 | 0.076–0.288 | 0.511 ± 0.016 | 0/5 | 0.000 ± 0.000 | 1.698 ± 0.067 | 0.327 ± 0.012 | 1.263 ± 0.038 |
| LLM_EXT | 0.802 ± 0.006 | 0.886 ± 0.002 | 0.820 ± 0.006 | 0.150 ± 0.026 | 0.075–0.276 | 0.500 ± 0.019 | 0/5 | 0.000 ± 0.000 | 0.339 ± 0.044 | 0.356 ± 0.005 | 1.493 ± 0.027 |

## trung_oulad

F1 of always predicting the positive class: 0.643. Groups scored: 20.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.565 ± 0.003 | 0.588 ± 0.001 | 0.547 ± 0.004 | 0.797 ± 0.016 | 0.705–0.883 | 0.710 ± 0.016 | 0/5 | – | – | – | – |
| LLM_EXT | 0.558 ± 0.004 | 0.580 ± 0.005 | 0.574 ± 0.005 | 1.000 ± 0.000 | 1.000–1.000 | 1.000 ± 0.000 | 0/5 | 0.000 ± 0.000 | 0.600 ± 0.086 | 0.457 ± 0.006 | 3.662 ± 0.011 |
| LLM_EXT_FAIR | 0.551 ± 0.007 | 0.571 ± 0.004 | 0.559 ± 0.010 | 0.998 ± 0.004 | 0.997–1.000 | 0.999 ± 0.002 | 0/5 | 0.000 ± 0.000 | 0.784 ± 0.021 | 0.488 ± 0.012 | 3.463 ± 0.053 |
| LLM_EPIC | 0.521 ± 0.015 | 0.526 ± 0.015 | 0.483 ± 0.018 | 1.000 ± 0.000 | 1.000–1.000 | 0.999 ± 0.002 | 1/5 | 0.600 ± 0.894 | 0.554 ± 0.096 | 0.351 ± 0.070 | 2.571 ± 0.319 |
| LLM_NOSEM | 0.488 ± 0.009 | 0.485 ± 0.009 | 0.467 ± 0.015 | – | 0.380–0.568 | – | 5/5 | 0.000 ± 0.000 | 0.497 ± 0.051 | 0.167 ± 0.018 | 0.570 ± 0.094 |

## trung_performance

F1 of always predicting the positive class: 0.708. Groups scored: 6.

| Method | Bal. acc | AUROC | F1 | Valid TPR gap | TPR gap 95% bootstrap | Valid DP gap | Uninformative | Groups lost | Share err (max) | Rate err (max) | Erasure ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| REAL_BASELINE | 0.702 ± 0.007 | 0.778 ± 0.005 | 0.730 ± 0.004 | 0.551 ± 0.026 | 0.362–0.843 | 0.672 ± 0.000 | 0/5 | – | – | – | – |
| LLM_EXT | 0.621 ± 0.020 | 0.675 ± 0.013 | 0.543 ± 0.037 | 0.636 ± 0.010 | 0.482–0.913 | 0.598 ± 0.044 | 0/5 | 0.000 ± 0.000 | 0.460 ± 0.070 | 0.367 ± 0.013 | 2.486 ± 0.045 |
| LLM_EXT_FAIR | 0.615 ± 0.015 | 0.668 ± 0.011 | 0.572 ± 0.023 | 0.916 ± 0.103 | 0.818–1.000 | 0.778 ± 0.062 | 0/5 | 0.000 ± 0.000 | 0.231 ± 0.021 | 0.373 ± 0.007 | 2.480 ± 0.020 |
| LLM_EPIC | 0.600 ± 0.020 | 0.654 ± 0.006 | 0.517 ± 0.059 | 0.522 ± 0.131 | 0.393–0.857 | 0.540 ± 0.047 | 0/5 | 0.200 ± 0.447 | 0.462 ± 0.071 | 0.244 ± 0.090 | 1.484 ± 0.323 |
| LLM_NOSEM | 0.579 ± 0.031 | 0.650 ± 0.022 | 0.501 ± 0.047 | 0.838 ± 0.112 | 0.694–1.000 | 0.832 ± 0.052 | 0/5 | 0.000 ± 0.000 | 0.322 ± 0.044 | 0.350 ± 0.023 | 2.356 ± 0.086 |

## RQ3: erasure in the data vs gap in the classifier

Spearman correlation across methods, per dataset, between the erasure ratio (synthetic / real outcome-rate spread) and the classifier's valid TPR gap relative to the real-data gap. Positive = methods that flatten group differences in the data also show smaller classifier gaps.

| Dataset | Methods | Spearman ρ | p |
|---|---|---|---|
| compas | 3 | – | – |
| law_school | 4 | -0.80 | 0.200 |
| trung_dropout | 4 | -1.00 | 0.000 |
| trung_oulad | 3 | – | – |
| trung_performance | 4 | 0.40 | 0.600 |
