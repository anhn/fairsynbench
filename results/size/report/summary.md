# Benchmark summary

Runs: 750 (750 ok, 0 failed). Mean ± sd over seeds. Methods ranked by balanced accuracy. Fairness gaps are max−min over intersectional groups on the real test set; *valid* gaps leave out degenerate runs (classifier predicts > 98% one class), whose gap near 0 means nothing was learned. Group fidelity compares synthetic data with real training data: *lost* = groups whose synthetic share is under half the real share; *erasure ratio* = spread of outcome rates across groups, synthetic / real (< 1 flattened, > 1 amplified).


## RQ2: cohort size

Same test set; training data = nested random subsamples of the training split.

### law_school: Group share error (max)

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.188 | 0.215 | 0.170 | 0.088 | 0.075 |
| BAYES_NET | 0.196 | 0.185 | 0.212 | 0.247 | 0.153 |
| BOOTSTRAP | 0.264 | 0.206 | 0.126 | 0.079 | 0.056 |
| CTGAN | 0.594 | 0.731 | 0.995 | 0.860 | 1.060 |
| GAUSSIAN_COPULA | 0.118 | 0.281 | 0.049 | 0.081 | 0.182 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.390 | 0.290 | 0.312 | 0.230 | 0.207 |
| TABFAIRGAN | 1.021 | 1.641 | 3.134 | 0.925 | 0.539 |
| TABFAIRGAN_FAIR | 0.782 | 1.628 | 1.419 | 2.350 | 0.557 |
| TVAE | 1.000 | 0.975 | 0.806 | 0.684 | 0.790 |

### law_school: Groups lost

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BAYES_NET | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BOOTSTRAP | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| CTGAN | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GAUSSIAN_COPULA | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.200 | 0.000 | 0.000 | 0.000 | 0.000 |
| TABFAIRGAN | 1.000 | 1.600 | 1.000 | 0.800 | 1.000 |
| TABFAIRGAN_FAIR | 0.800 | 1.200 | 1.400 | 1.000 | 0.800 |
| TVAE | 2.400 | 2.000 | 2.000 | 1.600 | 2.000 |

### law_school: Erasure ratio

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 1.068 | 1.125 | 1.035 | 1.022 | 0.966 |
| BAYES_NET | 1.387 | 1.077 | 1.057 | 0.961 | 0.830 |
| BOOTSTRAP | 1.763 | 1.137 | 1.214 | 1.087 | 1.035 |
| CTGAN | 0.819 | 0.378 | 0.622 | 2.562 | 3.489 |
| GAUSSIAN_COPULA | 0.483 | 0.430 | 0.545 | 0.305 | 0.157 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.893 | 1.374 | 1.472 | 1.487 | 1.250 |
| TABFAIRGAN | 0.240 | 0.253 | 0.103 | 2.313 | 1.734 |
| TABFAIRGAN_FAIR | 0.057 | 0.033 | 0.008 | 0.005 | 0.005 |
| TVAE | 0.000 | 0.017 | 0.010 | 1.442 | 2.968 |

### law_school: Balanced accuracy

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.538 | 0.652 | 0.646 | 0.636 | 0.645 |
| BAYES_NET | 0.546 | 0.581 | 0.607 | 0.608 | 0.625 |
| BOOTSTRAP | 0.568 | 0.619 | 0.632 | 0.643 | 0.642 |
| CTGAN | 0.504 | 0.502 | 0.517 | 0.641 | 0.659 |
| GAUSSIAN_COPULA | 0.506 | 0.521 | 0.533 | 0.512 | 0.505 |
| REAL_BASELINE | 0.571 | 0.628 | 0.658 | 0.651 | 0.658 |
| TABDDPM | 0.514 | 0.582 | 0.624 | 0.654 | 0.660 |
| TABFAIRGAN | 0.500 | 0.480 | 0.508 | 0.603 | 0.659 |
| TABFAIRGAN_FAIR | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| TVAE | 0.500 | 0.533 | 0.579 | 0.595 | 0.604 |

### trung_dropout: Group share error (max)

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.432 | 0.483 | 0.322 | 0.352 | 0.225 |
| BAYES_NET | 0.249 | 0.393 | 0.321 | 0.311 | 0.426 |
| BOOTSTRAP | 0.287 | 0.124 | 0.125 | 0.061 | 0.056 |
| CTGAN | 0.745 | 0.542 | 0.661 | 1.034 | 0.526 |
| GAUSSIAN_COPULA | 0.727 | 0.552 | 0.254 | 0.550 | 0.475 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.888 | 1.079 | 1.131 | 0.432 | 0.282 |
| TABFAIRGAN | 2.017 | 1.455 | 1.515 | 0.902 | 0.987 |
| TABFAIRGAN_FAIR | 1.292 | 1.075 | 1.237 | 1.504 | 0.488 |
| TVAE | 1.014 | 1.060 | 1.000 | 1.000 | 0.971 |

### trung_dropout: Groups lost

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BAYES_NET | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BOOTSTRAP | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| CTGAN | 0.000 | 0.200 | 0.200 | 0.200 | 0.400 |
| GAUSSIAN_COPULA | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.200 | 1.800 | 1.600 | 0.000 | 0.000 |
| TABFAIRGAN | 0.600 | 1.600 | 1.200 | 0.800 | 1.200 |
| TABFAIRGAN_FAIR | 0.200 | 0.000 | 1.000 | 0.000 | 0.400 |
| TVAE | 3.000 | 3.000 | 1.800 | 1.000 | 1.000 |

### trung_dropout: Erasure ratio

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.677 | 0.635 | 0.550 | 0.668 | 0.691 |
| BAYES_NET | 0.787 | 0.676 | 0.372 | 0.469 | 0.549 |
| BOOTSTRAP | 1.215 | 1.027 | 1.043 | 1.004 | 1.005 |
| CTGAN | 0.356 | 0.152 | 0.145 | 0.187 | 1.363 |
| GAUSSIAN_COPULA | 0.372 | 0.494 | 0.409 | 0.417 | 0.390 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.336 | 0.105 | 0.144 | 0.869 | 0.900 |
| TABFAIRGAN | 0.224 | 0.084 | 0.103 | 0.401 | 0.729 |
| TABFAIRGAN_FAIR | 0.315 | 0.137 | 0.035 | 0.086 | 0.070 |
| TVAE | – | – | 1.554 | 1.907 | 1.730 |

### trung_dropout: Balanced accuracy

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.779 | 0.797 | 0.799 | 0.806 | 0.826 |
| BAYES_NET | 0.797 | 0.798 | 0.797 | 0.795 | 0.800 |
| BOOTSTRAP | 0.814 | 0.825 | 0.845 | 0.857 | 0.861 |
| CTGAN | 0.488 | 0.510 | 0.503 | 0.543 | 0.729 |
| GAUSSIAN_COPULA | 0.757 | 0.666 | 0.697 | 0.772 | 0.775 |
| REAL_BASELINE | 0.828 | 0.842 | 0.848 | 0.857 | 0.864 |
| TABDDPM | 0.462 | 0.510 | 0.544 | 0.808 | 0.841 |
| TABFAIRGAN | 0.517 | 0.505 | 0.500 | 0.668 | 0.730 |
| TABFAIRGAN_FAIR | 0.546 | 0.501 | 0.500 | 0.688 | 0.771 |
| TVAE | 0.691 | 0.699 | 0.755 | 0.779 | 0.791 |

### trung_oulad: Group share error (max)

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.597 | 0.486 | 0.326 | 0.228 | 0.187 |
| BAYES_NET | 0.477 | 0.426 | 0.378 | 0.346 | 0.235 |
| BOOTSTRAP | 0.663 | 0.416 | 0.270 | 0.225 | 0.153 |
| CTGAN | 0.845 | 0.971 | 0.762 | 1.174 | 0.889 |
| GAUSSIAN_COPULA | 0.600 | 1.100 | 0.368 | 0.241 | 0.348 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.552 | 0.495 | 0.238 | 0.224 | 0.231 |
| TABFAIRGAN | 5.197 | 2.300 | 0.712 | 0.602 | 0.550 |
| TABFAIRGAN_FAIR | 4.024 | 1.488 | 0.867 | 0.484 | 0.341 |
| TVAE | 2.600 | 3.597 | 2.452 | 1.020 | 0.968 |

### trung_oulad: Groups lost

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.800 | 0.000 | 0.000 | 0.000 | 0.000 |
| BAYES_NET | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| BOOTSTRAP | 0.400 | 0.200 | 0.000 | 0.000 | 0.000 |
| CTGAN | 0.600 | 0.000 | 1.000 | 3.000 | 1.000 |
| GAUSSIAN_COPULA | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.000 | 0.600 | 0.000 | 0.000 | 0.000 |
| TABFAIRGAN | 8.000 | 5.400 | 0.400 | 0.200 | 0.600 |
| TABFAIRGAN_FAIR | 6.000 | 2.800 | 0.600 | 0.000 | 0.000 |
| TVAE | 8.400 | 12.200 | 8.800 | 3.200 | 2.200 |

### trung_oulad: Erasure ratio

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 1.155 | 1.096 | 1.170 | 1.349 | 0.903 |
| BAYES_NET | 1.119 | 1.009 | 0.770 | 0.518 | 0.375 |
| BOOTSTRAP | 1.463 | 1.349 | 1.322 | 1.327 | 1.126 |
| CTGAN | 0.925 | 0.935 | 0.961 | 1.006 | 1.377 |
| GAUSSIAN_COPULA | 0.898 | 0.602 | 0.755 | 0.482 | 0.567 |
| REAL_BASELINE | – | – | – | – | – |
| TABDDPM | 0.974 | 0.764 | 0.902 | 0.900 | 0.934 |
| TABFAIRGAN | 0.893 | 0.751 | 0.788 | 1.288 | 1.987 |
| TABFAIRGAN_FAIR | 0.495 | 0.471 | 0.568 | 0.607 | 0.514 |
| TVAE | 1.980 | 2.070 | 2.975 | 2.874 | 2.563 |

### trung_oulad: Balanced accuracy

| Method | n=250 | n=500 | n=1000 | n=2000 | n=3500 |
|---|---|---|---|---|---|
| ARF | 0.544 | 0.539 | 0.550 | 0.544 | 0.541 |
| BAYES_NET | 0.523 | 0.531 | 0.529 | 0.532 | 0.527 |
| BOOTSTRAP | 0.551 | 0.531 | 0.539 | 0.539 | 0.535 |
| CTGAN | 0.506 | 0.504 | 0.505 | 0.511 | 0.544 |
| GAUSSIAN_COPULA | 0.491 | 0.498 | 0.522 | 0.534 | 0.510 |
| REAL_BASELINE | 0.560 | 0.546 | 0.542 | 0.545 | 0.542 |
| TABDDPM | 0.530 | 0.521 | 0.541 | 0.539 | 0.547 |
| TABFAIRGAN | 0.506 | 0.505 | 0.502 | 0.518 | 0.547 |
| TABFAIRGAN_FAIR | 0.500 | 0.493 | 0.508 | 0.535 | 0.528 |
| TVAE | 0.538 | 0.545 | 0.542 | 0.556 | 0.557 |
