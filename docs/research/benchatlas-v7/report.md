# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `bb63a3cafebbc47f8062961d001f1bbe1bc48ede` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 54 / 0 / 17 | 44 / 0 / 27 |
| All (71) | Fit | 45 / 0 / 26 | 51 / 0 / 20 |
| All (71) | Peak worker RSS | 63 / 0 / 8 | 39 / 0 / 32 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 54 / 0 / 16 | 44 / 0 / 26 |
| Without Taxi (70) | Fit | 44 / 0 / 26 | 50 / 0 / 20 |
| Without Taxi (70) | Peak worker RSS | 62 / 0 / 8 | 38 / 0 / 32 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 33 / 33 | 70 / 34 / 19 |
| Without Taxi | 70 | 57 / 33 / 33 | 69 / 34 / 19 |
| ExtraTreesClassifier | 6 | 2 / 1 / 1 | 6 / 6 / 4 |
| ExtraTreesRegressor | 3 | 2 / 2 / 2 | 3 / 1 / 0 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 0 / 0 |
| HistGradientBoostingClassifier | 4 | 4 / 4 / 4 | 4 / 1 / 0 |
| HistGradientBoostingRegressor | 3 | 3 / 3 / 3 | 3 / 0 / 0 |
| IsolationForest | 6 | 3 / 3 / 3 | 6 / 2 / 0 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 2 |
| LogisticRegression | 16 | 11 / 3 / 3 | 16 / 5 / 2 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 0 |
| Ridge | 15 | 15 / 8 / 8 | 14 / 5 / 3 |
| RidgeClassifier | 8 | 8 / 7 / 7 | 8 / 8 / 8 |
| TfidfTransformer | 1 | 1 / 0 / 0 | 1 / 0 / 0 |

### Lower quality than scikit-learn

| Case | Metric | New Rust | scikit-learn |
|---|---|---:|---:|
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 | 55111.230519 |
| bank · LogisticRegression | AP ↑ | 0.410906 | 0.410914 |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 | 0.429022 |
| fraud · LogisticRegression | AP ↑ | 0.737544 | 0.740412 |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 | 0.795105 |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 | 0.954675 |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 | 0.929380 |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 | 0.558710 |
| thyroid · IsolationForest (64 trees) seed42 | AP ↑ | 0.285304 | 0.331932 |
| thyroid · IsolationForest (64 trees) seed43 | AP ↑ | 0.307204 | 0.350106 |
| shuttle · IsolationForest (64 trees) seed42 | AP ↑ | 0.977413 | 0.984915 |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 | 0.737893 |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 | 0.770620 |

### Largest cost gaps behind scikit-learn

Up to five cases per measure, ranked by absolute excess for the full workload. Small differences and single-round results need repeated measurements.

| Measure | Case | New Rust | scikit-learn | Excess |
|---|---|---:|---:|---:|
| Response (ms) | news · MultinomialNB | 78.184 | 37.209 | 40.976 |
| Response (ms) | porto · LogisticRegression | 45.467 | 9.156 | 36.311 |
| Response (ms) | imdb · MultinomialNB | 56.161 | 20.743 | 35.418 |
| Response (ms) | ieee · LogisticRegression | 20.340 | 4.611 | 15.729 |
| Response (ms) | taxi · Ridge | 19.190 | 3.519 | 15.672 |
| Fit (ms) | cover · LogisticRegression | 113,223.999 | 101,094.285 | 12,129.714 |
| Fit (ms) | ieee · LogisticRegression | 7,662.274 | 4,660.921 | 3,001.353 |
| Fit (ms) | mnist · KMeans pixels | 7,821.265 | 5,026.521 | 2,794.745 |
| Fit (ms) | har · LogisticRegression | 2,330.400 | 686.965 | 1,643.435 |
| Fit (ms) | mnist · KMeans PCA32 | 1,478.838 | 284.611 | 1,194.227 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 630.812 | 407.297 | 223.516 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 543.250 | 396.656 | 146.594 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 357.328 | 295.219 | 62.109 |
| Peak worker RSS (MiB) | imdb · MultinomialNB | 195.859 | 161.125 | 34.734 |
| Peak worker RSS (MiB) | adult · LogisticRegression | 137.047 | 127.531 | 9.516 |

### Which joint wins repeated?

Each screen compares its own candidate with the named reference. Both means the same dataset, model and variant met all four conditions in both screens. Timing variation can change membership.

| Reference | Prior | Current | Both | Prior only | Current only |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 29 | 33 | 24 | 5 | 9 |
| Old Rust | 29 | 19 | 13 | 16 | 6 |

### Which time gaps persisted on both clocks?

A gap requires strictly higher elapsed **and** process CPU time for new Rust on a batch case. Repeated gaps match the dataset, model, variant, phase and reference across screens. Interleaved replays have no per-phase CPU time. These counts help prioritize paired measurements; timing variation still matters.

| Reference | Phase | Prior | Current | Repeated |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 25 | 22 | 17 |
| scikit-learn | Response | 18 | 13 | 10 |
| Old Rust | Fit | 15 | 14 | 6 |
| Old Rust | Response | 7 | 17 | 3 |

All repeated gaps in milliseconds, sorted by current CPU excess within each group. Each difference uses that screen’s own candidate and reference.

| Reference | Phase | Case | Prior elapsed | Prior CPU | Current elapsed | Current CPU |
|---|---|---|---:|---:|---:|---:|
| scikit-learn | Fit | ieee · LogisticRegression | 345.942 | 346.087 | 3001.353 | 787.446 |
| scikit-learn | Fit | mnist · KMeans pixels | 435.201 | 436.451 | 2794.745 | 620.843 |
| scikit-learn | Fit | har · LogisticRegression | 494.086 | 482.527 | 1643.435 | 594.270 |
| scikit-learn | Fit | porto · LogisticRegression | 93.839 | 93.825 | 1052.223 | 276.280 |
| scikit-learn | Fit | santander · LogisticRegression | 64.118 | 65.774 | 386.281 | 219.564 |
| scikit-learn | Fit | adult · LogisticRegression | 21.657 | 21.847 | 1052.666 | 105.656 |
| scikit-learn | Fit | movies · Ridge | 49.929 | 50.434 | 23.526 | 58.619 |
| scikit-learn | Fit | credit · LogisticRegression | 0.168 | 0.209 | 128.718 | 50.569 |
| scikit-learn | Fit | fraud · LogisticRegression | 14.515 | 37.707 | 26.014 | 34.622 |
| scikit-learn | Fit | mnist · KMeans PCA32 | 16.699 | 17.051 | 1194.227 | 32.623 |
| scikit-learn | Fit | olist · LogisticRegression | 4.745 | 4.781 | 16.371 | 18.984 |
| scikit-learn | Fit | ames · Ridge | 3.379 | 3.376 | 60.867 | 17.463 |
| scikit-learn | Fit | imdb · MultinomialNB | 1.176 | 1.197 | 28.045 | 11.191 |
| scikit-learn | Fit | digits · KMeans seed42 | 1.108 | 1.269 | 37.008 | 5.293 |
| scikit-learn | Fit | digits · KMeans seed43 | 0.521 | 0.627 | 54.461 | 3.099 |
| scikit-learn | Fit | bike · Ridge calendar | 1.572 | 3.120 | 2.325 | 2.472 |
| scikit-learn | Fit | bank · LogisticRegression | 20.319 | 4.433 | 45.668 | 2.083 |
| scikit-learn | Response | imdb · MultinomialNB | 2.102 | 2.104 | 35.418 | 27.446 |
| scikit-learn | Response | arxiv · RidgeClassifier | 2.162 | 2.166 | 13.650 | 6.969 |
| scikit-learn | Response | taxi · Ridge | 2.610 | 2.614 | 15.672 | 5.962 |
| scikit-learn | Response | porto · LogisticRegression | 0.504 | 0.611 | 36.311 | 3.893 |
| scikit-learn | Response | santander · LogisticRegression | 1.818 | 1.965 | 7.456 | 3.496 |
| scikit-learn | Response | ieee · LogisticRegression | 0.279 | 0.343 | 15.729 | 1.969 |
| scikit-learn | Response | adult · LogisticRegression | 0.347 | 0.408 | 8.504 | 1.430 |
| scikit-learn | Response | har · LogisticRegression | 0.582 | 0.566 | 4.274 | 1.099 |
| scikit-learn | Response | mol · ExtraTreesClassifier (32 trees) | 0.223 | 0.229 | 1.606 | 0.730 |
| scikit-learn | Response | rossmann · Ridge | 0.339 | 0.340 | 0.365 | 0.256 |
| Old Rust | Fit | housing · ExtraTreesRegressor (32 trees) | 73.682 | 7.411 | 12.780 | 2.925 |
| Old Rust | Fit | veterans · LogisticRegression fold2 | 0.122 | 0.121 | 128.681 | 1.576 |
| Old Rust | Fit | thyroid · IsolationForest (64 trees) seed43 | 0.033 | 0.021 | 1.688 | 1.264 |
| Old Rust | Fit | veterans · LogisticRegression fold1 | 0.100 | 0.106 | 49.399 | 0.833 |
| Old Rust | Fit | concrete · ExtraTreesRegressor (32 trees) | 0.686 | 0.431 | 0.507 | 0.700 |
| Old Rust | Fit | shuttle · IsolationForest (64 trees) seed44 | 0.228 | 0.231 | 0.213 | 0.133 |
| Old Rust | Response | veterans · LogisticRegression fold2 | 0.001 | 0.001 | 0.021 | 0.022 |
| Old Rust | Response | veterans · LogisticRegression fold4 | 0.002 | 0.002 | 0.017 | 0.017 |
| Old Rust | Response | energy · Ridge fold2 | 0.002 | 0.005 | 0.014 | 0.004 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.788 / 0.524 / 2.642 | 0.023 / 0.018 / 0.716 | 63.4 / 63.4 / 119.3 | 1.50× / 1.31× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 6.929 / 2.759 / 25.858 | 0.386 / 0.107 / 1.338 | 64.5 / 63.7 / 127.5 | 2.51× / 3.60× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 5.848 / 4.763 / 14.391 | 0.054 / 0.070 / 0.286 | 63.4 / 63.1 / 127.6 | 1.23× / 0.77× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.058 / 0.039 / 0.410 | 0.010 / 0.005 / 0.096 | 62.9 / 62.5 / 118.8 | 1.48× / 2.12× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 32.004 / 32.511 / 41.947 | 1.468 / 0.260 / 2.709 | 66.1 / 65.8 / 132.8 | 0.98× / 5.64× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 5.965 / 3.756 / 12.861 | 0.263 / 0.320 / 0.506 | 63.2 / 63.0 / 128.1 | 1.59× / 0.82× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.424 / 0.532 / 1.484 | 0.027 / 0.027 / 0.078 | 64.6 / 66.6 / 118.9 | 0.80× / 1.03× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 14.141 / 10.325 / 8.000 | 0.293 / 0.305 / 0.286 | 84.2 / 83.5 / 137.2 | 1.37× / 0.96× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 589.501 / 332.622 / 384.061 | 33.745 / 4.911 / 10.620 | 89.5 / 93.5 / 162.1 | 1.77× / 6.87× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 77.442 / 41.519 / 52.652 | 0.510 / 0.658 / 2.442 | 66.2 / 65.3 / 129.1 | 1.87× / 0.78× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 1.093 / 0.942 / 1.991 | 0.076 / 0.089 / 0.177 | 67.4 / 67.2 / 123.9 | 1.16× / 0.85× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 860.297 / 873.077 / 670.381 | 29.162 / 10.287 / 27.254 | 94.8 / 95.2 / 177.6 | 0.99× / 2.83× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 132.967 / 73.057 / 97.816 | 2.057 / 2.100 / 7.447 | 69.7 / 67.9 / 130.5 | 1.82× / 0.98× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 358.065 / 71.549 / 25.881 | 6.086 / 15.054 / 0.529 | 100.4 / 100.8 / 138.7 | 5.00× / 0.40× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 2,362.311 / 1,711.815 / 899.081 | 46.889 / 21.394 / 37.231 | 118.0 / 111.6 / 173.7 | 1.38× / 2.19× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 1,619.307 / 604.968 / 1,164.334 | 3.445 / 3.151 / 53.530 | 103.7 / 109.0 / 151.5 | 2.68× / 1.09× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 274.009 / 177.114 / 151.100 | 2.758 / 1.156 / 1.479 | 213.3 / 205.0 / 200.9 | 1.55× / 2.39× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 8,046.672 / 3,353.235 / 6,086.646 | 830.404 / 84.501 / 135.954 | 219.7 / 227.4 / 267.2 | 2.40× / 9.83× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 13,098.137 / 5,530.856 / 11,996.765 | 104.358 / 109.693 / 650.489 | 208.3 / 218.2 / 268.8 | 2.37× / 0.95× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 7,389.685 / 2,330.400 / 686.965 | 23.934 / 6.067 / 1.793 | 139.3 / 144.4 / 166.3 | 3.17× / 3.94× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 849.043 / 580.422 / 633.761 | 27.508 / 10.915 / 15.726 | 157.2 / 156.3 / 200.7 | 1.46× / 2.52× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 7,942.517 / 5,649.863 / 47,582.772 | 13.091 / 15.608 / 320.942 | 146.8 / 158.5 / 206.6 | 1.41× / 0.84× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 200,034.929 / 113,223.999 / 101,094.285 | 331.692 / 40.375 / 141.107 | 516.7 / 344.3 / 339.6 | 1.77× / 8.22× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 253,930.657 / 2,167.160 / 6,639.430 | 124.081 / 8.996 / 62.352 | 1136.2 / 837.5 / 1173.7 | 117.17× / 13.79× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 79.113 / 19.560 / 268.909 | 447.449 / 78.184 / 37.209 | 118.9 / 119.1 / 159.5 | 4.04× / 5.72× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 24.015 / 39.878 / 11.833 | 48.188 / 56.161 / 20.743 | 221.3 / 195.9 / 161.1 | 0.60× / 0.86× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 223.992 / 158.230 / 134.703 | 0.279 / 0.228 / 1.550 | 64.8 / 77.6 / 130.8 | 1.42× / 1.22× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 1,399.919 / 1,391.017 / 338.351 | 9.093 / 10.118 / 1.614 | 145.3 / 137.0 / 127.5 | 1.01× / 0.90× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 19.195 / 66.842 / 5.975 | 1.780 / 0.265 / 0.426 | 69.8 / 71.5 / 119.6 | 0.29× / 6.73× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 24.033 / 18.780 / 103.904 | 26.279 / 14.196 / 14.400 | 74.4 / 74.3 / 134.9 | 1.28× / 1.85× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.413 / 0.106 / 1.005 | 0.022 / 0.024 / 0.261 | 63.0 / 63.1 / 118.5 | 3.76× / 0.92× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 1.625 / 2.915 / 75.559 | 19.747 / 3.343 / 8.000 | 63.1 / 63.5 / 128.7 | 0.61× / 9.14× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 2.180 / 2.084 / 275.645 | 144.359 / 47.784 / 189.240 | 69.3 / 69.6 / 133.8 | 1.26× / 3.74× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 9.113 / 35.877 / 16.493 | 0.012 / 0.029 / 0.430 | 66.4 / 66.6 / 120.1 | 0.30× / 0.44× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 2,775.903 / 4,854.818 / 110,174.274 | 624.127 / 1,259.187 / 49,417.975 | 66.0 / 66.1 / 112.0 | 0.57× / 0.50× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 5,567.675 / 6,563.712 / 60,448.194 | 1,303.023 / 1,603.327 / 25,970.235 | 60.9 / 64.3 / 99.2 | 0.85× / 0.81× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 121.851 / 43.954 / 29.558 | 5.030 / 1.352 / 0.957 | 66.2 / 66.3 / 130.7 | 2.77× / 3.22× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 40,253.850 / 7,821.265 / 5,026.521 | 91.131 / 40.000 / 118.384 | 865.8 / 871.8 / 910.4 | 5.15× / 2.28× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 1,744.231 / 1,478.838 / 284.611 | 4.436 / 2.268 / 1.579 | 99.0 / 98.6 / 161.1 | 1.18× / 1.96× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 8,793.562 / 48.416 / 115.312 | 7.010 / 2.565 / 3.522 | 382.2 / 245.9 / 368.2 | 181.63× / 2.73× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 132.298 / 3.070 / 11.399 | 0.737 / 0.352 / 0.674 | 77.0 / 69.8 / 130.7 | 34.04× / 2.13× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 17,290.272 / 1,982.231 / 2,559.716 | 43.573 / 15.292 / 13.685 | 131.6 / 136.2 / 182.1 | 8.72× / 2.85× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 7,579.023 / 368.033 / 404.074 | 74.915 / 32.247 / 18.597 | 528.2 / 324.8 / 525.8 | 20.59× / 2.32× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 12.897 / 16.483 / 16.433 | 129.636 / 155.776 / 257.562 | 148.5 / 148.8 / 182.9 | 0.78× / 0.83× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 383.244 / 777.026 / 648.308 | 5.084 / 4.175 / 22.773 | 206.2 / 208.3 / 205.2 | 0.49× / 1.22× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 6,991.370 / 7,662.274 / 4,660.921 | 14.843 / 20.340 / 4.611 | 392.5 / 357.3 / 295.2 | 0.91× / 0.73× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 1,590.373 / 1,539.005 / 486.782 | 14.430 / 45.467 / 9.156 | 594.6 / 543.2 / 396.7 | 1.03× / 0.32× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 1,995.534 / 574.977 / 188.696 | 11.127 / 13.825 / 6.369 | 659.9 / 630.8 / 407.3 | 3.47× / 0.80× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 210.774 / 81.127 / 64.755 | 1.102 / 0.622 / 0.727 | 112.9 / 113.6 / 145.0 | 2.60× / 1.77× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 4,920.844 / 90.103 / 3,518.768 | 3.085 / 1.558 / 1.193 | 337.0 / 277.7 / 320.8 | 54.61× / 1.98× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 23.610 / 12.387 / 7.314 | 1.252 / 1.337 / 1.508 | 86.3 / 86.1 / 135.1 | 1.91× / 0.94× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 532.309 / 10.077 / 12.793 | 7.123 / 4.109 / 4.584 | 148.2 / 115.3 / 177.5 | 52.83× / 1.73× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 30,043.891 / 57.552 / 40,595.880 | 7.292 / 19.190 / 3.519 | 434.9 / 342.2 / 404.9 | 522.03× / 0.38× |

## Memory above the start of each phase

MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. Increase is the median of each round’s peak minus its own starting RSS. Query starts after fitting, so retained memory can reduce the apparent increase. Short peaks can escape sampling. Online updates and predictions share one replay and have no separate phase measurements.

| Case | Fit peak | Fit increase | Query peak | Query increase |
|---|---:|---:|---:|---:|
| cancer · LogisticRegression | 63.05 / 63.11 / 119.19 | 0.75 / 0.84 / 0.41 | 63.36 / 63.42 / 119.27 | 0.25 / 0.23 / 0.06 |
| cancer · ExtraTreesClassifier (32 trees) | 64.12 / 63.36 / 127.47 | 1.59 / 1.48 / 1.11 | 64.52 / 63.67 / 127.55 | 0.20 / 0.12 / 0.05 |
| cancer · HistGradientBoostingClassifier | 63.19 / 62.77 / 127.59 | 1.05 / 1.14 / 0.83 | 63.42 / 63.09 / 127.64 | 0.11 / 0.09 / 0.03 |
| concrete · Ridge | 62.61 / 62.25 / 118.69 | 0.53 / 0.59 / 0.16 | 62.88 / 62.53 / 118.77 | 0.17 / 0.20 / 0.03 |
| concrete · ExtraTreesRegressor (32 trees) | 65.58 / 65.39 / 130.62 | 3.72 / 3.88 / 4.20 | 66.06 / 65.81 / 132.84 | 0.19 / 0.12 / 0.06 |
| concrete · HistGradientBoostingRegressor | 62.91 / 62.81 / 128.11 | 0.89 / 0.98 / 1.05 | 63.16 / 63.02 / 128.12 | 0.09 / 0.08 / 0.03 |
| bike · Ridge | 64.09 / 64.70 / 118.83 | 1.80 / 1.91 / 0.22 | 64.59 / 66.56 / 118.92 | 0.39 / 0.22 / 0.06 |
| bike · Ridge calendar | 81.50 / 81.06 / 137.08 | 9.69 / 9.42 / 8.31 | 84.20 / 83.48 / 137.20 | 2.20 / 1.95 / 0.09 |
| bike · ExtraTreesRegressor (32 trees) | 81.36 / 80.78 / 157.06 | 18.86 / 18.09 / 30.31 | 89.52 / 93.52 / 162.12 | 0.20 / 0.19 / 0.12 |
| bike · HistGradientBoostingRegressor | 64.72 / 64.89 / 128.77 | 2.48 / 2.48 / 1.41 | 66.20 / 65.27 / 129.09 | 0.14 / 0.11 / 0.06 |
| housing · Ridge | 66.67 / 66.97 / 122.39 | 2.95 / 2.94 / 1.91 | 67.38 / 67.25 / 123.89 | 0.44 / 0.19 / 0.03 |
| housing · ExtraTreesRegressor (32 trees) | 83.98 / 84.00 / 168.05 | 20.34 / 20.22 / 39.22 | 94.84 / 95.22 / 177.62 | 0.59 / 0.19 / 0.03 |
| housing · HistGradientBoostingRegressor | 67.38 / 67.48 / 130.52 | 3.33 / 3.64 / 1.75 | 69.67 / 67.86 / 130.55 | 0.14 / 0.12 / 0.03 |
| bank · LogisticRegression | 95.81 / 96.42 / 138.09 | 16.67 / 16.81 / 1.92 | 100.38 / 100.80 / 138.70 | 3.64 / 3.69 / 0.03 |
| bank · ExtraTreesClassifier (32 trees) | 105.25 / 103.84 / 166.48 | 25.92 / 24.44 / 22.52 | 117.97 / 111.59 / 173.73 | 3.64 / 3.66 / 0.03 |
| bank · HistGradientBoostingClassifier | 99.30 / 99.41 / 150.08 | 19.70 / 19.97 / 6.14 | 103.70 / 109.05 / 151.50 | 3.61 / 3.62 / 0.03 |
| fraud · LogisticRegression | 196.27 / 193.38 / 199.06 | 65.38 / 62.50 / 12.11 | 213.30 / 205.05 / 200.88 | 13.23 / 4.41 / 0.03 |
| fraud · ExtraTreesClassifier (32 trees) | 204.05 / 202.75 / 267.17 | 73.48 / 72.06 / 72.23 | 219.73 / 227.39 / 239.19 | 13.22 / 13.25 / 19.77 |
| fraud · HistGradientBoostingClassifier | 208.28 / 209.30 / 268.75 | 77.95 / 78.53 / 73.66 | 177.97 / 218.19 / 241.97 | 27.14 / 26.22 / 13.19 |
| har · LogisticRegression | 139.28 / 139.34 / 165.52 | 33.38 / 33.22 / 2.86 | 133.81 / 144.41 / 166.33 | 25.64 / 4.67 / 0.08 |
| har · ExtraTreesClassifier (32 trees) | 143.38 / 142.19 / 193.52 | 36.44 / 36.14 / 23.17 | 157.17 / 156.33 / 200.73 | 12.81 / 12.83 / 6.36 |
| har · HistGradientBoostingClassifier | 144.77 / 144.38 / 206.61 | 37.97 / 38.14 / 35.66 | 146.75 / 158.53 / 121.69 | 25.39 / 12.80 / 13.62 |
| cover · LogisticRegression | 516.73 / 344.30 / 302.95 | 207.70 / 301.16 / 256.12 | 321.39 / 277.75 / 339.61 | 103.84 / 61.06 / 64.06 |
| fashion · RidgeClassifier | 1136.23 / 784.83 / 1164.70 | 1092.27 / 716.19 / 1124.00 | 386.06 / 837.47 / 1173.66 | 0.00 / 68.86 / 59.94 |
| news · MultinomialNB | 112.53 / 112.97 / 155.19 | 31.12 / 31.41 / 27.33 | 118.88 / 119.08 / 159.53 | 6.09 / 5.92 / 2.50 |
| imdb · MultinomialNB | 219.94 / 194.19 / 159.36 | 80.50 / 55.20 / 6.33 | 221.33 / 195.86 / 161.12 | 0.44 / 0.30 / 0.98 |
| movies · Ridge | 64.78 / 73.12 / 127.17 | 7.64 / 7.75 / 6.12 | 61.89 / 77.64 / 130.84 | 0.20 / 0.14 / 0.19 |
| adult · LogisticRegression | 131.14 / 131.22 / 124.67 | 28.84 / 29.03 / 35.89 | 145.28 / 137.05 / 127.53 | 13.61 / 5.23 / 2.97 |
| ames · Ridge | 69.75 / 69.84 / 117.22 | 4.62 / 4.78 / 4.95 | 66.56 / 71.50 / 119.61 | 0.12 / 0.19 / 0.05 |
| ecg · ExtraTreesClassifier (32 trees) | 68.88 / 68.64 / 132.11 | 2.16 / 1.97 / 1.08 | 74.44 / 74.28 / 134.94 | 5.00 / 5.02 / 2.80 |
| energy · Ridge fold1 | 62.73 / 57.89 / 109.11 | 0.70 / 0.83 / 0.34 | 62.97 / 58.30 / 109.19 | 0.14 / 0.14 / 0.05 |
| energy · Ridge fold2 | 62.62 / 59.70 / 108.11 | 0.69 / 0.80 / 0.45 | 62.84 / 59.94 / 108.19 | 0.14 / 0.11 / 0.03 |
| energy · Ridge fold3 | 62.47 / 62.53 / 118.48 | 0.73 / 0.77 / 0.17 | 62.69 / 62.73 / 118.55 | 0.12 / 0.11 / 0.03 |
| energy · Ridge fold4 | 62.61 / 62.80 / 114.42 | 0.69 / 0.78 / 0.22 | 62.83 / 63.00 / 114.48 | 0.12 / 0.11 / 0.03 |
| energy · Ridge fold5 | 59.30 / 62.92 / 111.67 | 0.70 / 0.83 / 0.58 | 59.53 / 63.11 / 111.75 | 0.12 / 0.11 / 0.05 |
| thyroid · IsolationForest (64 trees) seed42 | 62.61 / 63.12 / 128.36 | 0.77 / 0.73 / 1.66 | 62.83 / 63.47 / 128.72 | 0.16 / 0.16 / 0.12 |
| thyroid · IsolationForest (64 trees) seed43 | 62.86 / 56.92 / 117.95 | 0.98 / 1.11 / 1.56 | 63.08 / 57.27 / 118.06 | 0.14 / 0.17 / 0.14 |
| thyroid · IsolationForest (64 trees) seed44 | 55.59 / 54.41 / 105.22 | 0.17 / 1.09 / 2.39 | 55.78 / 54.95 / 105.39 | 0.00 / 0.20 / 0.12 |
| shuttle · IsolationForest (64 trees) seed42 | 68.34 / 69.00 / 133.28 | 3.47 / 3.44 / 3.77 | 69.33 / 69.53 / 133.80 | 0.91 / 0.45 / 0.14 |
| shuttle · IsolationForest (64 trees) seed43 | 68.70 / 68.66 / 113.61 | 3.47 / 3.45 / 5.38 | 69.25 / 69.56 / 113.86 | 0.48 / 0.83 / 0.06 |
| shuttle · IsolationForest (64 trees) seed44 | 61.00 / 68.31 / 79.97 | 3.03 / 3.45 / 4.67 | 61.53 / 69.31 / 68.53 | 0.77 / 0.92 / 0.33 |
| veterans · LogisticRegression fold1 | 59.67 / 65.23 / 107.33 | 2.38 / 2.31 / 1.25 | 60.88 / 65.75 / 107.39 | 0.14 / 0.12 / 0.06 |
| veterans · LogisticRegression fold2 | 64.95 / 58.72 / 118.98 | 1.84 / 2.31 / 0.59 | 66.31 / 59.12 / 119.11 | 0.14 / 0.16 / 0.03 |
| veterans · LogisticRegression fold3 | 65.23 / 65.00 / 119.97 | 2.31 / 2.23 / 0.44 | 66.38 / 66.64 / 120.02 | 0.14 / 0.12 / 0.03 |
| veterans · LogisticRegression fold4 | 65.12 / 65.23 / 119.64 | 1.75 / 2.34 / 0.61 | 66.31 / 65.45 / 119.70 | 0.14 / 0.12 / 0.03 |
| veterans · LogisticRegression fold5 | 64.56 / 65.38 / 120.09 | 1.75 / 2.45 / 0.44 | 65.95 / 66.55 / 120.12 | 0.14 / 0.12 / 0.03 |
| digits · KMeans seed42 | 64.61 / 65.09 / 129.47 | 1.72 / 1.72 / 0.55 | 65.77 / 66.25 / 130.42 | 0.19 / 0.17 / 0.03 |
| digits · KMeans seed43 | 64.78 / 65.08 / 129.78 | 1.70 / 1.73 / 0.58 | 65.94 / 66.27 / 130.73 | 0.19 / 0.16 / 0.03 |
| digits · KMeans seed44 | 65.02 / 64.83 / 129.30 | 1.69 / 1.75 / 1.38 | 66.16 / 65.98 / 130.25 | 1.06 / 0.16 / 0.03 |
| mnist · KMeans pixels | 814.06 / 811.12 / 910.41 | 719.47 / 602.75 / 364.34 | 865.80 / 871.78 / 852.34 | 120.70 / 119.67 / 59.77 |
| mnist · KMeans PCA32 | 95.62 / 95.77 / 160.34 | 16.19 / 16.78 / 16.00 | 99.02 / 98.58 / 161.11 | 2.67 / 2.72 / 0.03 |
| cifar · RidgeClassifier | 382.25 / 228.86 / 367.56 | 231.97 / 80.73 / 160.23 | 375.81 / 245.89 / 368.17 | 29.52 / 14.94 / 0.08 |
| esc · RidgeClassifier fold1 | 71.02 / 67.22 / 124.95 | 7.14 / 3.50 / 5.91 | 73.64 / 69.80 / 130.73 | 0.22 / 0.25 / 0.06 |
| esc · RidgeClassifier fold2 | 70.42 / 67.06 / 125.36 | 7.22 / 3.72 / 6.02 | 74.72 / 68.98 / 126.97 | 0.22 / 0.23 / 0.05 |
| esc · RidgeClassifier fold3 | 70.27 / 67.20 / 120.62 | 7.19 / 3.70 / 6.00 | 72.89 / 69.80 / 123.80 | 0.22 / 0.25 / 0.06 |
| esc · RidgeClassifier fold4 | 70.86 / 66.91 / 125.67 | 7.12 / 3.53 / 5.33 | 77.03 / 69.64 / 128.06 | 0.22 / 0.25 / 0.06 |
| esc · RidgeClassifier fold5 | 70.39 / 67.56 / 125.58 | 7.22 / 3.69 / 5.81 | 74.62 / 69.30 / 130.17 | 0.22 / 0.23 / 0.08 |
| mol · ExtraTreesClassifier (32 trees) | 131.59 / 131.28 / 180.52 | 35.70 / 34.98 / 20.16 | 90.09 / 136.20 / 182.08 | 9.45 / 3.97 / 0.86 |
| arxiv · RidgeClassifier | 528.20 / 321.45 / 522.95 | 328.23 / 122.30 / 268.03 | 511.11 / 324.78 / 525.77 | 47.86 / 0.23 / 0.05 |
| beir · TfidfTransformer | 91.33 / 92.53 / 128.22 | 22.33 / 23.12 / 12.50 | 148.48 / 148.75 / 182.89 | 54.81 / 54.83 / 54.64 |
| credit · LogisticRegression | 193.28 / 200.81 / 200.05 | 64.27 / 69.58 / 12.27 | 206.22 / 208.27 / 205.16 | 13.33 / 5.23 / 0.89 |
| ieee · LogisticRegression | 369.92 / 357.33 / 295.22 | 143.08 / 201.39 / 11.83 | 392.47 / 344.36 / 284.75 | 64.11 / 37.75 / 34.77 |
| porto · LogisticRegression | 489.48 / 537.59 / 396.66 | 287.80 / 309.69 / 12.27 | 594.61 / 543.25 / 380.00 | 104.61 / 5.30 / 36.44 |
| santander · LogisticRegression | 622.55 / 622.39 / 406.42 | 253.09 / 252.64 / 65.23 | 659.86 / 630.81 / 407.30 | 120.17 / 4.33 / 0.64 |
| olist · LogisticRegression | 107.84 / 108.89 / 144.34 | 23.20 / 24.23 / 3.05 | 112.92 / 113.64 / 144.95 | 2.70 / 2.75 / 0.03 |
| rossmann · Ridge | 327.70 / 266.59 / 320.72 | 179.12 / 166.41 / 115.06 | 337.05 / 277.72 / 320.81 | 9.27 / 8.80 / 0.05 |
| amazon · Ridge | 79.91 / 80.00 / 134.58 | 7.05 / 6.94 / 5.59 | 86.33 / 86.11 / 135.11 | 5.33 / 5.36 / 0.50 |
| m5 · Ridge | 147.70 / 114.92 / 170.92 | 53.23 / 20.73 / 20.34 | 148.16 / 115.33 / 177.52 | 0.12 / 0.09 / 6.56 |
| taxi · Ridge | 434.59 / 331.16 / 404.92 | 242.06 / 138.77 / 156.05 | 434.89 / 342.25 / 334.08 | 37.88 / 11.00 / 27.33 |

## Worker CPU time

Process CPU time across all worker threads during the same calls, excluding warm-up. The main table uses elapsed time.

The CPU clock brackets the elapsed interval. Its reported resolution is 1 µs. Very short calls can include appreciable clock overhead. CPU time can exceed elapsed time.

How often did new Rust use less time on the 69 batch cases? Both requires lower elapsed and CPU time on the same case. Ties count for neither clock. Joint wins above use elapsed time.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 43 | 42 | 38 |
| scikit-learn | Response | 52 | 53 | 49 |
| Old Rust | Fit | 51 | 53 | 49 |
| Old Rust | Response | 44 | 49 | 41 |

CPU times in milliseconds, **old Rust / new Rust / Python**.

| Case | Fit CPU ms | Response CPU ms |
|---|---:|---:|
| cancer · LogisticRegression | 0.695 / 0.528 / 2.595 | 0.037 / 0.020 / 0.237 |
| cancer · ExtraTreesClassifier (32 trees) | 6.806 / 2.771 / 25.409 | 0.400 / 0.118 / 1.341 |
| cancer · HistGradientBoostingClassifier | 5.840 / 4.745 / 14.252 | 0.066 / 0.073 / 0.298 |
| concrete · Ridge | 0.070 / 0.054 / 0.417 | 0.012 / 0.006 / 0.098 |
| concrete · ExtraTreesRegressor (32 trees) | 31.718 / 32.418 / 41.535 | 1.476 / 0.272 / 2.638 |
| concrete · HistGradientBoostingRegressor | 5.984 / 3.761 / 12.821 | 0.275 / 0.308 / 0.517 |
| bike · Ridge | 0.454 / 0.522 / 1.464 | 0.037 / 0.028 / 0.088 |
| bike · Ridge calendar | 8.484 / 8.889 / 6.417 | 0.283 / 0.309 / 0.290 |
| bike · ExtraTreesRegressor (32 trees) | 357.419 / 319.847 / 286.779 | 32.498 / 4.821 / 9.364 |
| bike · HistGradientBoostingRegressor | 75.321 / 39.989 / 46.218 | 0.520 / 0.670 / 2.346 |
| housing · Ridge | 1.097 / 0.952 / 1.944 | 0.093 / 0.106 / 0.169 |
| housing · ExtraTreesRegressor (32 trees) | 847.964 / 850.889 / 657.157 | 28.578 / 10.026 / 26.969 |
| housing · HistGradientBoostingRegressor | 124.413 / 68.103 / 80.528 | 1.763 / 1.853 / 7.133 |
| bank · LogisticRegression | 37.530 / 24.745 / 22.662 | 0.754 / 0.601 / 0.529 |
| bank · ExtraTreesClassifier (32 trees) | 2,278.824 / 959.195 / 876.556 | 46.309 / 18.665 / 36.575 |
| bank · HistGradientBoostingClassifier | 872.757 / 568.072 / 475.086 | 3.283 / 3.115 / 18.009 |
| fraud · LogisticRegression | 220.839 / 170.300 / 135.678 | 2.261 / 1.203 / 1.437 |
| fraud · ExtraTreesClassifier (32 trees) | 7,483.622 / 2,526.944 / 5,670.520 | 370.438 / 82.757 / 132.925 |
| fraud · HistGradientBoostingClassifier | 2,595.211 / 2,255.409 / 1,352.957 | 28.854 / 28.035 / 47.346 |
| har · LogisticRegression | 4,751.807 / 1,170.499 / 576.229 | 13.165 / 2.784 / 1.685 |
| har · ExtraTreesClassifier (32 trees) | 830.577 / 531.996 / 600.004 | 26.172 / 10.317 / 15.008 |
| har · HistGradientBoostingClassifier | 5,920.952 / 5,334.808 / 4,676.325 | 12.570 / 14.272 / 77.118 |
| cover · LogisticRegression | 67,989.905 / 23,220.832 / 22,973.653 | 107.369 / 22.504 / 17.234 |
| fashion · RidgeClassifier | 78,277.111 / 566.641 / 895.317 | 25.908 / 8.467 / 8.166 |
| news · MultinomialNB | 14.994 / 13.299 / 55.120 | 93.120 / 22.574 / 29.462 |
| imdb · MultinomialNB | 21.457 / 23.034 / 11.843 | 42.678 / 47.367 / 19.922 |
| movies · Ridge | 157.757 / 154.060 / 95.441 | 0.220 / 0.230 / 0.657 |
| adult · LogisticRegression | 351.393 / 188.540 / 82.883 | 4.735 / 2.808 / 1.378 |
| ames · Ridge | 12.307 / 23.077 / 5.614 | 0.162 / 0.209 / 0.387 |
| ecg · ExtraTreesClassifier (32 trees) | 22.351 / 15.483 / 56.507 | 24.047 / 11.116 / 11.296 |
| energy · Ridge fold1 | 0.235 / 0.065 / 0.998 | 0.027 / 0.024 / 0.309 |
| energy · Ridge fold2 | 0.306 / 0.106 / 0.855 | 0.038 / 0.043 / 0.189 |
| energy · Ridge fold3 | 0.277 / 0.134 / 1.397 | 0.048 / 0.018 / 0.305 |
| energy · Ridge fold4 | 0.348 / 0.154 / 1.173 | 0.038 / 0.029 / 0.266 |
| energy · Ridge fold5 | 0.227 / 0.130 / 0.781 | 0.025 / 0.033 / 0.143 |
| thyroid · IsolationForest (64 trees) seed42 | 1.631 / 2.561 / 104.040 | 7.986 / 3.240 / 12.576 |
| thyroid · IsolationForest (64 trees) seed43 | 1.542 / 2.805 / 45.066 | 6.507 / 2.989 / 6.389 |
| thyroid · IsolationForest (64 trees) seed44 | 1.406 / 1.304 / 55.989 | 5.937 / 1.447 / 7.586 |
| shuttle · IsolationForest (64 trees) seed42 | 2.171 / 1.732 / 82.428 | 46.752 / 11.837 / 38.779 |
| shuttle · IsolationForest (64 trees) seed43 | 3.533 / 2.705 / 86.847 | 47.402 / 13.981 / 36.237 |
| shuttle · IsolationForest (64 trees) seed44 | 1.698 / 1.831 / 91.585 | 39.159 / 13.482 / 37.793 |
| veterans · LogisticRegression fold1 | 3.748 / 4.580 / 3.661 | 0.025 / 0.065 / 0.133 |
| veterans · LogisticRegression fold2 | 3.814 / 5.390 / 5.160 | 0.018 / 0.041 / 0.352 |
| veterans · LogisticRegression fold3 | 4.732 / 4.270 / 6.212 | 0.025 / 0.013 / 0.447 |
| veterans · LogisticRegression fold4 | 4.438 / 4.990 / 7.117 | 0.015 / 0.032 / 0.378 |
| veterans · LogisticRegression fold5 | 4.701 / 5.159 / 10.752 | 0.015 / 0.018 / 0.375 |
| digits · KMeans seed42 | 37.928 / 12.188 / 6.894 | 1.504 / 0.586 / 0.499 |
| digits · KMeans seed43 | 17.065 / 10.059 / 6.960 | 1.082 / 0.586 / 0.777 |
| digits · KMeans seed44 | 17.038 / 10.553 / 8.637 | 0.776 / 0.529 / 0.613 |
| mnist · KMeans pixels | 21,743.763 / 2,724.898 / 2,104.055 | 76.309 / 26.831 / 10.655 |
| mnist · KMeans PCA32 | 436.307 / 253.551 / 220.928 | 2.984 / 1.115 / 1.546 |
| cifar · RidgeClassifier | 3,333.442 / 44.629 / 102.859 | 5.264 / 2.554 / 3.498 |
| esc · RidgeClassifier fold1 | 86.389 / 3.024 / 9.601 | 0.959 / 0.357 / 0.603 |
| esc · RidgeClassifier fold2 | 80.371 / 3.365 / 7.959 | 0.694 / 0.447 / 0.697 |
| esc · RidgeClassifier fold3 | 45.600 / 3.041 / 8.877 | 0.356 / 0.383 / 0.718 |
| esc · RidgeClassifier fold4 | 86.864 / 3.741 / 5.611 | 0.751 / 0.409 / 0.518 |
| esc · RidgeClassifier fold5 | 58.129 / 1.994 / 8.470 | 0.472 / 0.204 / 0.949 |
| mol · ExtraTreesClassifier (32 trees) | 10,055.357 / 1,431.218 / 1,713.160 | 30.445 / 12.133 / 11.402 |
| arxiv · RidgeClassifier | 3,336.288 / 96.555 / 137.820 | 51.112 / 25.237 / 18.268 |
| beir · TfidfTransformer | 12.524 / 14.189 / 16.279 | 127.085 / 143.176 / 251.834 |
| credit · LogisticRegression | 240.291 / 269.823 / 219.254 | 2.739 / 2.293 / 2.482 |
| ieee · LogisticRegression | 2,826.468 / 2,507.850 / 1,720.404 | 7.508 / 5.803 / 3.834 |
| porto · LogisticRegression | 697.522 / 604.928 / 328.648 | 12.742 / 10.491 / 6.598 |
| santander · LogisticRegression | 556.357 / 407.101 / 187.537 | 10.015 / 9.896 / 6.400 |
| olist · LogisticRegression | 85.995 / 73.641 / 54.657 | 0.821 / 0.619 / 0.722 |
| rossmann · Ridge | 3,687.226 / 85.787 / 2,412.276 | 2.700 / 1.490 / 1.235 |
| amazon · Ridge | 3.942 / 6.974 / 7.261 | 0.839 / 1.330 / 1.498 |
| m5 · Ridge | 205.748 / 7.481 / 11.995 | 6.300 / 3.992 / 4.405 |
| taxi · Ridge | 27,429.312 / 48.474 / 32,104.718 | 7.164 / 9.087 / 3.125 |

The interleaved streams have one CPU measurement for the entire replay.

| Case | Replay CPU ms |
|---|---:|
| electricity · GaussianNB raw | 616.453 / 724.935 / 24,549.465 |
| electricity · GaussianNB history | 673.882 / 687.212 / 25,413.854 |

## Checks and task-specific results

For ECG, adjusted decisions divide each probability by the square root of its class's training count before taking the argmax. This is a scoring diagnostic outside the timed calls. The main table and log loss use the original probabilities.

Isolation Forest: all three engines sampled rows with replacement. Tree draws differ across libraries.

- cancer · LogisticRegression: control 0.500000; max absolute new Rust/Python probability gap 4.885e-15; log_loss 0.077265 / 0.077265 / 0.077265; steps 20 / 20 / 20
- cancer · ExtraTreesClassifier (32 trees): control 0.500000; max absolute new Rust/Python probability gap 0.2734; log_loss 0.099087 / 0.099087 / 0.105562
- cancer · HistGradientBoostingClassifier: control 0.500000; max absolute new Rust/Python probability gap 0.01745; log_loss 0.091247 / 0.091247 / 0.091429
- concrete · Ridge: control 16.053687
- concrete · ExtraTreesRegressor (32 trees): control 16.053687
- concrete · HistGradientBoostingRegressor: control 16.053687
- bike · Ridge: control 174.984601
- bike · Ridge calendar: control 174.984601
- bike · ExtraTreesRegressor (32 trees): control 174.984601
- bike · HistGradientBoostingRegressor: control 174.984601
- housing · Ridge: control 114485.635431
- housing · ExtraTreesRegressor (32 trees): control 114485.635431
- housing · HistGradientBoostingRegressor: control 114485.635431
- bank · LogisticRegression: control 0.116997; max absolute new Rust/Python probability gap 0.000861; log_loss 0.298361 / 0.298361 / 0.298366; steps 12 / 12 / 12
- bank · ExtraTreesClassifier (32 trees): control 0.116997; max absolute new Rust/Python probability gap 0.3501; log_loss 0.290622 / 0.290622 / 0.290746
- bank · HistGradientBoostingClassifier: control 0.116997; max absolute new Rust/Python probability gap 3.152e-09; log_loss 0.283973 / 0.283973 / 0.283973
- fraud · LogisticRegression: control 0.001317; max absolute new Rust/Python probability gap 0.13; log_loss 0.003119 / 0.003119 / 0.003090; steps 18 / 18 / 22
- fraud · ExtraTreesClassifier (32 trees): control 0.001317; max absolute new Rust/Python probability gap 0.1991; log_loss 0.002783 / 0.002783 / 0.002760
- fraud · HistGradientBoostingClassifier: control 0.001317; max absolute new Rust/Python probability gap 8.686e-09; log_loss 0.003272 / 0.003272 / 0.003272
- har · LogisticRegression: control 0.051378; max absolute new Rust/Python probability gap 0.3845; log_loss 0.139629 / 0.139629 / 0.138981; steps 123 / 123 / 111
- har · ExtraTreesClassifier (32 trees): control 0.051378; max absolute new Rust/Python probability gap 0.375; log_loss 0.288470 / 0.288470 / 0.280693
- har · HistGradientBoostingClassifier: control 0.051378; max absolute new Rust/Python probability gap 0.1894; log_loss 0.183955 / 0.183955 / 0.184918
- cover · LogisticRegression: control 0.487604; max absolute new Rust/Python probability gap 0.07381; log_loss 0.631277 / 0.631277 / 0.631170; macro_f1 0.530213 / 0.530213 / 0.531089; steps 188 / 188 / 227
- fashion · RidgeClassifier: max absolute old/new margin difference 1.02e-10
- news · MultinomialNB: max absolute new Rust/Python probability gap 3.343e-13; log_loss 1.134386 / 1.134386 / 1.134386
- imdb · MultinomialNB: max absolute new Rust/Python probability gap 6.317e-14; log_loss 0.421364 / 0.421364 / 0.421364
- movies · Ridge: control 1.033411
- adult · LogisticRegression: max absolute new Rust/Python probability gap 0.007939; log_loss 0.319707 / 0.319707 / 0.319680; brier 0.101864 / 0.101864 / 0.101865; steps 30 / 30 / 33; by_sex {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18554327808471455}, "Female": {"count": 5421, "error": 0.07083563918096292}}
- ecg · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.4062; log_loss 0.421581 / 0.421581 / 0.438161; adjusted_macro_f1 0.587368 / 0.587368 / 0.601206; recall [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9984773505900266, 0.9528301886792453, 0.27906976744186046, 0.33714285714285713, 0.0]; adjusted_recall [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9870574800152265, 0.8968553459119497, 0.5, 0.5085714285714286, 0.2727272727272727]
- energy · Ridge fold1: max absolute error vs augmented solve 1.28e-13 / 9.31e-13 / 5.18e-12; max absolute old/new prediction difference 1e-12; heating 3.445350 / 3.445350 / 3.445350; cooling 4.076096 / 4.076096 / 4.076096
- energy · Ridge fold2: max absolute error vs augmented solve 1.6e-13 / 9.45e-13 / 3.84e-12; max absolute old/new prediction difference 8.81e-13; heating 3.303579 / 3.303579 / 3.303579; cooling 4.471024 / 4.471024 / 4.471024
- energy · Ridge fold3: max absolute error vs augmented solve 0.0136 / 8.17e-14 / 6.96e-13; max absolute old/new prediction difference 0.0136; heating 1.526798 / 1.527755 / 1.527755; cooling 2.142492 / 2.142892 / 2.142892
- energy · Ridge fold4: max absolute error vs augmented solve 4.8e-14 / 8.53e-14 / 1.28e-13; max absolute old/new prediction difference 1.14e-13; heating 5.903902 / 5.903902 / 5.903902; cooling 5.659563 / 5.659563 / 5.659563
- energy · Ridge fold5: max absolute error vs augmented solve 7.82e-14 / 4.26e-14 / 9.77e-14; max absolute old/new prediction difference 5.68e-14; heating 6.724496 / 6.724496 / 6.724496; cooling 6.830568 / 6.830568 / 6.830568
- thyroid · IsolationForest (64 trees) seed42: control 0.078984
- thyroid · IsolationForest (64 trees) seed43: control 0.081590
- thyroid · IsolationForest (64 trees) seed44: control 0.061026
- shuttle · IsolationForest (64 trees) seed42: control 0.074447
- shuttle · IsolationForest (64 trees) seed43: control 0.076077
- shuttle · IsolationForest (64 trees) seed44: control 0.069253
- veterans · LogisticRegression fold1: steps 8 / 8 / 8; pairs 356 / 356 / 356
- veterans · LogisticRegression fold2: steps 8 / 8 / 8; pairs 356 / 356 / 356
- veterans · LogisticRegression fold3: steps 8 / 8 / 8; pairs 342 / 342 / 342
- veterans · LogisticRegression fold4: steps 8 / 8 / 8; pairs 324 / 324 / 324
- veterans · LogisticRegression fold5: steps 8 / 8 / 8; pairs 328 / 328 / 328
- electricity · GaussianNB raw: control 0.853155; rolling_min 0.510000 / 0.510000 / 0.510000; rolling_last 0.752000 / 0.752000 / 0.752000
- electricity · GaussianNB history: control 0.853155; rolling_min 0.830000 / 0.830000 / 0.830000; rolling_last 0.897000 / 0.897000 / 0.897000
- digits · KMeans seed42: steps 26 / 26 / 26; inertia 71211.5 / 71211.5 / 71211.5
- digits · KMeans seed43: steps 17 / 17 / 17; inertia 71521.8 / 71521.8 / 71521.8
- digits · KMeans seed44: steps 23 / 23 / 23; inertia 71547.6 / 71547.6 / 71547.6
- mnist · KMeans pixels: steps 30 / 30 / 30; inertia 2.36134e+06 / 2.36134e+06 / 2.36134e+06
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 5,765.2 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
- cifar · RidgeClassifier: max absolute old/new margin difference 2.87e-12
- esc · RidgeClassifier fold1: max absolute old/new margin difference 1.96e-12
- esc · RidgeClassifier fold2: max absolute old/new margin difference 1.71e-12
- esc · RidgeClassifier fold3: max absolute old/new margin difference 1.66e-12
- esc · RidgeClassifier fold4: max absolute old/new margin difference 2.51e-12
- esc · RidgeClassifier fold5: max absolute old/new margin difference 7.52e-12
- mol · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.5312; log_loss 0.125864 / 0.125864 / 0.132560
- arxiv · RidgeClassifier: max absolute old/new margin difference 2.22e-13
- beir · TfidfTransformer: control 0.659629
- credit · LogisticRegression: max absolute new Rust/Python probability gap 0.01354; log_loss 0.251825 / 0.251825 / 0.251824; steps 20 / 20 / 21
- ieee · LogisticRegression: max absolute new Rust/Python probability gap 0.05866; log_loss 0.132355 / 0.132355 / 0.131985; steps 108 / 108 / 100
- porto · LogisticRegression: max absolute new Rust/Python probability gap 0.002789; log_loss 0.152748 / 0.152748 / 0.152748; steps 14 / 14 / 14
- santander · LogisticRegression: max absolute new Rust/Python probability gap 0.00228; log_loss 0.232775 / 0.232775 / 0.232782; steps 8 / 8 / 8
- olist · LogisticRegression: max absolute new Rust/Python probability gap 0.001735; log_loss 0.293903 / 0.293903 / 0.293903; steps 11 / 11 / 11
- rossmann · Ridge: max absolute error vs sparse solve 1.98e-08 / 1.99e-13 / 2e-08; max absolute old/new prediction difference 1.98e-08; closure_errors 0 / 0 / 0
- amazon · Ridge: control 0.010542
- m5 · Ridge: control 0.869701; max absolute error vs augmented solve 1.76e-11 / 3.02e-10 / 3.02e-10; max absolute old/new prediction difference 3.02e-10
- taxi · Ridge: training pickup-zone median 7.640380 min MAE; pickup zone/hour/weekend median 7.413559 min; max absolute error vs sparse solve 0.000703 / 5.25e-10 / 3.75e-08; max absolute old/new prediction difference 0.000703

## Individual cases and timing ranges

Ranges span all timed calls. The two memory columns are per-phase peaks. The online case uses summed update and prediction time and one shared replay peak. The retrieval case includes indexing and ranking. Unsupervised fits receive no labels.

| Case | Train / query × features | Engine | Score | Fit ms (range) | Response ms (range) | µs/query | Fit MiB | Query MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.788 (0.732–0.844) | 0.023 (0.010–0.037) | 0.204 | 63.0 | 63.4 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.524 (0.475–0.573) | 0.018 (0.012–0.024) | 0.156 | 63.1 | 63.4 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 2.642 (2.266–3.017) | 0.716 (0.127–1.305) | 6.278 | 119.2 | 119.3 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 6.929 (6.654–7.203) | 0.386 (0.311–0.462) | 3.390 | 64.1 | 64.5 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 2.759 (2.677–2.842) | 0.107 (0.099–0.116) | 0.942 | 63.4 | 63.7 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 25.858 (25.708–26.007) | 1.338 (1.228–1.448) | 11.735 | 127.5 | 127.5 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 5.848 (5.746–5.951) | 0.054 (0.048–0.061) | 0.478 | 63.2 | 63.4 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 4.763 (4.553–4.973) | 0.070 (0.057–0.084) | 0.618 | 62.8 | 63.1 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 14.391 (13.643–15.139) | 0.286 (0.249–0.323) | 2.507 | 127.6 | 127.6 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.058 (0.040–0.075) | 0.010 (0.004–0.016) | 0.048 | 62.6 | 62.9 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.039 (0.030–0.048) | 0.005 (0.003–0.006) | 0.023 | 62.2 | 62.5 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.410 (0.354–0.467) | 0.096 (0.067–0.126) | 0.467 | 118.7 | 118.8 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 32.004 (31.549–32.459) | 1.468 (1.429–1.508) | 7.128 | 65.6 | 66.1 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 32.511 (32.339–32.682) | 0.260 (0.233–0.288) | 1.264 | 65.4 | 65.8 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 41.947 (40.140–43.753) | 2.709 (2.639–2.779) | 13.151 | 130.6 | 132.8 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 5.965 (5.786–6.144) | 0.263 (0.194–0.331) | 1.276 | 62.9 | 63.2 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.756 (3.711–3.801) | 0.320 (0.263–0.376) | 1.552 | 62.8 | 63.0 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 12.861 (12.508–13.213) | 0.506 (0.450–0.561) | 2.454 | 128.1 | 128.1 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.424 (0.422–0.427) | 0.027 (0.023–0.032) | 0.008 | 64.1 | 64.6 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.532 (0.511–0.552) | 0.027 (0.021–0.032) | 0.008 | 64.7 | 66.6 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.484 (1.474–1.493) | 0.078 (0.061–0.096) | 0.023 | 118.8 | 118.9 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 14.141 (12.501–15.781) | 0.293 (0.186–0.400) | 0.084 | 81.5 | 84.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 10.325 (9.774–10.876) | 0.305 (0.174–0.436) | 0.088 | 81.1 | 83.5 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 8.000 (7.895–8.104) | 0.286 (0.200–0.373) | 0.082 | 137.1 | 137.2 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 589.501 (418.752–760.250) | 33.745 (29.050–38.441) | 9.708 | 81.4 | 89.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 332.622 (328.348–336.896) | 4.911 (4.446–5.376) | 1.413 | 80.8 | 93.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 384.061 (358.119–410.003) | 10.620 (9.316–11.923) | 3.055 | 157.1 | 162.1 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 77.442 (77.247–77.636) | 0.510 (0.451–0.570) | 0.147 | 64.7 | 66.2 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 41.519 (41.184–41.854) | 0.658 (0.634–0.682) | 0.189 | 64.9 | 65.3 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 52.652 (49.663–55.641) | 2.442 (2.406–2.477) | 0.702 | 128.8 | 129.1 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 1.093 (0.985–1.200) | 0.076 (0.051–0.102) | 0.018 | 66.7 | 67.4 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 0.942 (0.929–0.956) | 0.089 (0.049–0.130) | 0.022 | 67.0 | 67.2 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.991 (1.915–2.067) | 0.177 (0.140–0.214) | 0.043 | 122.4 | 123.9 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 860.297 (838.324–882.270) | 29.162 (29.131–29.192) | 7.064 | 84.0 | 94.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 873.077 (775.336–970.818) | 10.287 (9.813–10.762) | 2.492 | 84.0 | 95.2 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 670.381 (649.229–691.533) | 27.254 (26.943–27.565) | 6.602 | 168.0 | 177.6 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 132.967 (131.312–134.622) | 2.057 (1.931–2.183) | 0.498 | 67.4 | 69.7 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 73.057 (69.027–77.087) | 2.100 (2.048–2.152) | 0.509 | 67.5 | 67.9 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 97.816 (88.976–106.655) | 7.447 (7.432–7.462) | 1.804 | 130.5 | 130.5 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 358.065 (304.246–411.883) | 6.086 (2.582–9.589) | 0.673 | 95.8 | 100.4 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 71.549 (52.784–90.313) | 15.054 (11.767–18.341) | 1.665 | 96.4 | 100.8 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 25.881 (24.612–27.150) | 0.529 (0.430–0.628) | 0.058 | 138.1 | 138.7 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 2,362.311 (2,030.315–2,694.307) | 46.889 (42.395–51.384) | 5.185 | 105.2 | 118.0 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 1,711.815 (1,213.820–2,209.810) | 21.394 (20.110–22.677) | 2.366 | 103.8 | 111.6 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 899.081 (858.828–939.335) | 37.231 (36.880–37.582) | 4.117 | 166.5 | 173.7 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 1,619.307 (1,090.175–2,148.439) | 3.445 (3.083–3.807) | 0.381 | 99.3 | 103.7 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 604.968 (595.791–614.145) | 3.151 (3.058–3.243) | 0.348 | 99.4 | 109.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 1,164.334 (966.057–1,362.610) | 53.530 (33.237–73.823) | 5.919 | 150.1 | 151.5 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 274.009 (235.958–312.059) | 2.758 (2.430–3.085) | 0.048 | 196.3 | 213.3 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 177.114 (166.185–188.042) | 1.156 (1.104–1.208) | 0.020 | 193.4 | 205.0 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 151.100 (149.018–153.181) | 1.479 (1.279–1.679) | 0.026 | 199.1 | 200.9 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 8,046.672 (7,834.213–8,259.131) | 830.404 (622.416–1,038.392) | 14.578 | 204.0 | 219.7 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 3,353.235 (2,580.748–4,125.721) | 84.501 (84.183–84.819) | 1.483 | 202.8 | 227.4 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 6,086.646 (6,059.644–6,113.648) | 135.954 (135.672–136.236) | 2.387 | 267.2 | 239.2 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 13,098.137 (7,700.034–18,496.239) | 104.358 (64.701–144.015) | 1.832 | 208.3 | 178.0 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 5,530.856 (4,047.028–7,014.683) | 109.693 (47.449–171.937) | 1.926 | 209.3 | 218.2 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 11,996.765 (9,409.675–14,583.856) | 650.489 (612.842–688.137) | 11.420 | 268.8 | 242.0 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 7,389.685 (6,901.149–7,878.222) | 23.934 (22.648–25.219) | 8.121 | 139.3 | 133.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 2,330.400 (1,921.446–2,739.353) | 6.067 (4.401–7.733) | 2.059 | 139.3 | 144.4 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 686.965 (664.099–709.831) | 1.793 (1.650–1.937) | 0.609 | 165.5 | 166.3 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 849.043 (778.475–919.611) | 27.508 (26.411–28.605) | 9.334 | 143.4 | 157.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 580.422 (554.257–606.587) | 10.915 (10.692–11.137) | 3.704 | 142.2 | 156.3 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 633.761 (621.657–645.866) | 15.726 (15.489–15.964) | 5.336 | 193.5 | 200.7 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 7,942.517 (7,597.481–8,287.554) | 13.091 (12.359–13.822) | 4.442 | 144.8 | 146.8 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 5,649.863 (5,293.682–6,006.044) | 15.608 (15.009–16.208) | 5.296 | 144.4 | 158.5 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 47,582.772 (29,231.195–65,934.349) | 320.942 (167.829–474.055) | 108.905 | 206.6 | 121.7 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 200,034.929 (164,343.467–235,726.390) | 331.692 (132.822–530.562) | 2.854 | 516.7 | 321.4 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 113,223.999 (95,154.734–131,293.263) | 40.375 (29.322–51.428) | 0.347 | 344.3 | 277.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 101,094.285 (78,950.222–123,238.348) | 141.107 (60.035–222.179) | 1.214 | 303.0 | 339.6 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 253,930.657 (220,830.119–287,031.195) | 124.081 (46.167–201.995) | 12.408 | 1136.2 | 386.1 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 2,167.160 (841.679–3,492.642) | 8.996 (8.611–9.382) | 0.900 | 784.8 | 837.5 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 6,639.430 (5,478.645–7,800.216) | 62.352 (9.282–115.422) | 6.235 | 1164.7 | 1173.7 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 79.113 (15.490–142.736) | 447.449 (353.658–541.240) | 59.406 | 112.5 | 118.9 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 19.560 (19.506–19.614) | 78.184 (26.486–129.882) | 10.380 | 113.0 | 119.1 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 268.909 (175.296–362.521) | 37.209 (33.850–40.567) | 4.940 | 155.2 | 159.5 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 24.015 (21.467–26.562) | 48.188 (45.358–51.017) | 1.928 | 219.9 | 221.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 39.878 (30.555–49.200) | 56.161 (55.226–57.096) | 2.246 | 194.2 | 195.9 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 11.833 (11.807–11.859) | 20.743 (20.366–21.120) | 0.830 | 159.4 | 161.1 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 223.992 (178.783–269.202) | 0.279 (0.180–0.377) | 0.014 | 64.8 | 61.9 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 158.230 (156.499–159.960) | 0.228 (0.206–0.249) | 0.011 | 73.1 | 77.6 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 134.703 (121.200–148.206) | 1.550 (1.117–1.984) | 0.078 | 127.2 | 130.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 1,399.919 (690.742–2,109.096) | 9.093 (4.732–13.454) | 0.558 | 131.1 | 145.3 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 1,391.017 (1,339.341–1,442.693) | 10.118 (6.342–13.895) | 0.621 | 131.2 | 137.0 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 338.351 (334.833–341.868) | 1.614 (1.534–1.694) | 0.099 | 124.7 | 127.5 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 19.195 (14.952–23.439) | 1.780 (0.130–3.429) | 6.095 | 69.8 | 66.6 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 66.842 (42.323–91.361) | 0.265 (0.167–0.363) | 0.906 | 69.8 | 71.5 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 5.975 (5.924–6.026) | 0.426 (0.323–0.529) | 1.459 | 117.2 | 119.6 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 24.033 (22.815–25.251) | 26.279 (24.425–28.134) | 5.840 | 68.9 | 74.4 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 18.780 (17.783–19.776) | 14.196 (12.001–16.391) | 3.155 | 68.6 | 74.3 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 103.904 (84.960–122.847) | 14.400 (11.322–17.478) | 3.200 | 132.1 | 134.9 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.230 (0.214–0.246) | 0.022 (0.011–0.034) | 0.116 | 62.7 | 63.0 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.061 (0.036–0.086) | 0.024 (0.007–0.042) | 0.126 | 57.9 | 58.3 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 1.005 (0.748–1.261) | 0.431 (0.105–0.757) | 2.246 | 109.1 | 109.2 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 2.676 (0.441–4.911) | 0.034 (0.012–0.055) | 0.175 | 62.6 | 62.8 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.080 (0.064–0.096) | 0.048 (0.011–0.084) | 0.248 | 59.7 | 59.9 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.851 (0.663–1.038) | 0.191 (0.105–0.278) | 0.997 | 108.1 | 108.2 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.413 (0.225–0.601) | 0.022 (0.009–0.036) | 0.175 | 62.5 | 62.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.106 (0.074–0.137) | 0.016 (0.008–0.023) | 0.121 | 62.5 | 62.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 1.389 (1.117–1.661) | 0.261 (0.137–0.385) | 2.042 | 118.5 | 118.5 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.722 (0.272–1.172) | 0.033 (0.010–0.057) | 0.261 | 62.6 | 62.8 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.263 (0.172–0.353) | 0.024 (0.009–0.039) | 0.188 | 62.8 | 63.0 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 1.929 (0.961–2.898) | 0.263 (0.123–0.402) | 2.051 | 114.4 | 114.5 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.222 (0.195–0.248) | 0.022 (0.008–0.035) | 0.169 | 59.3 | 59.5 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 2.666 (0.117–5.215) | 0.028 (0.007–0.049) | 0.218 | 62.9 | 63.1 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.759 (0.546–0.973) | 0.114 (0.086–0.142) | 0.889 | 111.7 | 111.8 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 1.625 (1.579–1.672) | 44.290 (7.827–80.753) | 30.419 | 62.6 | 62.8 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 2.915 (2.773–3.057) | 3.343 (3.277–3.409) | 2.296 | 63.1 | 63.5 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 182.548 (139.393–225.704) | 16.141 (15.913–16.370) | 11.086 | 128.4 | 128.7 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 2.635 (1.468–3.802) | 19.747 (6.553–32.942) | 13.771 | 62.9 | 63.1 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 4.323 (2.585–6.062) | 3.409 (2.973–3.845) | 2.377 | 56.9 | 57.3 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 48.261 (44.295–52.227) | 6.614 (6.255–6.973) | 4.612 | 118.0 | 118.1 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 1.587 (1.456–1.718) | 13.583 (7.464–19.701) | 9.419 | 55.6 | 55.8 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 1.775 (1.361–2.188) | 1.486 (1.425–1.547) | 1.031 | 54.4 | 55.0 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 75.559 (61.222–89.897) | 8.000 (7.212–8.788) | 5.548 | 105.2 | 105.4 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 2.180 (2.023–2.337) | 56.593 (53.955–59.230) | 5.764 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 1.727 (1.601–1.853) | 12.341 (11.899–12.783) | 1.257 | 69.0 | 69.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 136.998 (128.772–145.224) | 95.109 (78.549–111.670) | 9.686 | 133.3 | 133.8 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 4.068 (3.229–4.907) | 144.359 (81.063–207.655) | 14.702 | 68.7 | 69.2 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 2.911 (2.862–2.959) | 130.795 (14.262–247.327) | 13.321 | 68.7 | 69.6 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 610.640 (356.424–864.856) | 209.035 (206.501–211.570) | 21.289 | 113.6 | 113.9 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 1.871 (1.658–2.083) | 178.765 (78.386–279.145) | 18.206 | 61.0 | 61.5 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 2.084 (1.615–2.553) | 47.784 (14.568–80.999) | 4.866 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 275.645 (111.636–439.654) | 189.240 (47.109–331.370) | 19.273 | 80.0 | 68.5 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 7.296 (6.705–7.888) | 0.011 (0.004–0.018) | 0.399 | 59.7 | 60.9 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 56.695 (50.406–62.985) | 0.069 (0.044–0.095) | 2.481 | 65.2 | 65.8 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 3.722 (3.324–4.120) | 0.130 (0.076–0.183) | 4.632 | 107.3 | 107.4 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 9.113 (7.646–10.581) | 0.016 (0.006–0.027) | 0.585 | 65.0 | 66.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 137.794 (125.909–149.679) | 0.037 (0.008–0.066) | 1.318 | 58.7 | 59.1 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 5.781 (4.166–7.395) | 0.430 (0.231–0.628) | 15.347 | 119.0 | 119.1 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 10.907 (10.422–11.393) | 0.008 (0.006–0.010) | 0.294 | 65.2 | 66.4 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 35.877 (19.418–52.336) | 0.011 (0.005–0.016) | 0.400 | 65.0 | 66.6 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 142.687 (6.045–279.328) | 2.770 (0.468–5.073) | 102.606 | 120.0 | 120.0 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 12.175 (7.754–16.595) | 0.012 (0.006–0.018) | 0.454 | 65.1 | 66.3 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 34.818 (21.690–47.947) | 0.029 (0.008–0.050) | 1.069 | 65.2 | 65.5 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 16.493 (15.303–17.684) | 0.532 (0.495–0.568) | 19.685 | 119.6 | 119.7 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 7.574 (6.088–9.060) | 0.012 (0.007–0.018) | 0.451 | 64.6 | 66.0 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 22.026 (11.296–32.757) | 0.015 (0.008–0.022) | 0.548 | 65.4 | 66.5 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 29.659 (14.728–44.591) | 0.389 (0.269–0.508) | 14.391 | 120.1 | 120.1 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 2,775.903 (2,549.857–3,001.949) | 624.127 (533.516–714.739) | 14.085 | shared 66.0 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 4,854.818 (2,154.955–7,554.682) | 1,259.187 (694.857–1,823.517) | 28.416 | shared 66.1 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 110,174.274 (69,476.558–150,871.989) | 49,417.975 (30,850.380–67,985.571) | 1115.228 | shared 112.0 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 5,567.675 (5,006.432–6,128.918) | 1,303.023 (1,129.318–1,476.728) | 29.406 | shared 60.9 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 6,563.712 (6,379.538–6,747.886) | 1,603.327 (1,546.433–1,660.220) | 36.183 | shared 64.3 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 60,448.194 (41,211.812–79,684.576) | 25,970.235 (17,921.668–34,018.801) | 586.077 | shared 99.2 | — |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 121.851 (107.664–136.037) | 10.903 (1.818–19.989) | 6.068 | 64.6 | 65.8 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 43.954 (40.648–47.261) | 3.384 (2.445–4.322) | 1.883 | 65.1 | 66.2 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 6.947 (6.929–6.965) | 0.472 (0.399–0.544) | 0.262 | 129.5 | 130.4 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 126.607 (45.353–207.862) | 1.425 (1.186–1.665) | 0.793 | 64.8 | 65.9 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 84.019 (43.194–124.843) | 1.092 (1.029–1.155) | 0.608 | 65.1 | 66.3 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 29.558 (23.821–35.295) | 0.974 (0.736–1.213) | 0.542 | 129.8 | 130.7 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 96.395 (79.940–112.849) | 5.030 (4.376–5.685) | 2.799 | 65.0 | 66.2 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 24.530 (21.092–27.967) | 1.352 (1.227–1.476) | 0.752 | 64.8 | 66.0 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 68.324 (55.335–81.312) | 0.957 (0.666–1.248) | 0.532 | 129.3 | 130.2 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 40,253.850 (37,539.661–42,968.040) | 91.131 (89.959–92.302) | 9.113 | 814.1 | 865.8 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 7,821.265 (5,125.874–10,516.657) | 40.000 (34.410–45.590) | 4.000 | 811.1 | 871.8 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 5,026.521 (4,365.543–5,687.498) | 118.384 (108.896–127.873) | 11.838 | 910.4 | 852.3 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 1,744.231 (1,651.761–1,836.701) | 4.436 (3.914–4.957) | 0.444 | 95.6 | 99.0 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 1,478.838 (1,115.775–1,841.900) | 2.268 (2.183–2.354) | 0.227 | 95.8 | 98.6 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 284.611 (255.679–313.542) | 1.579 (1.450–1.708) | 0.158 | 160.3 | 161.1 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 8,793.562 (8,587.888–8,999.237) | 7.010 (6.240–7.781) | 0.701 | 382.2 | 375.8 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 48.416 (47.765–49.066) | 2.565 (2.475–2.654) | 0.256 | 228.9 | 245.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 115.312 (109.431–121.193) | 3.522 (3.358–3.687) | 0.352 | 367.6 | 368.2 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 140.710 (106.622–174.798) | 32.951 (23.765–42.136) | 82.377 | 71.0 | 73.6 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 3.070 (2.758–3.381) | 0.352 (0.309–0.396) | 0.881 | 67.2 | 69.8 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 11.399 (9.522–13.276) | 0.602 (0.521–0.683) | 1.505 | 125.0 | 130.7 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 93.429 (92.123–94.736) | 0.631 (0.617–0.645) | 1.577 | 70.4 | 74.7 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 7.277 (4.048–10.505) | 0.542 (0.377–0.708) | 1.356 | 67.1 | 69.0 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 8.208 (7.989–8.426) | 0.674 (0.512–0.837) | 1.686 | 125.4 | 127.0 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 47.100 (45.747–48.453) | 0.353 (0.312–0.394) | 0.883 | 70.3 | 72.9 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 3.030 (2.735–3.324) | 0.352 (0.307–0.398) | 0.881 | 67.2 | 69.8 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 20.867 (17.590–24.144) | 3.858 (0.995–6.721) | 9.645 | 120.6 | 123.8 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 145.414 (106.120–184.707) | 0.861 (0.820–0.903) | 2.154 | 70.9 | 77.0 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 4.272 (3.649–4.896) | 0.404 (0.360–0.449) | 1.011 | 66.9 | 69.6 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 5.651 (5.648–5.654) | 0.497 (0.408–0.586) | 1.244 | 125.7 | 128.1 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 132.298 (69.826–194.769) | 0.737 (0.431–1.043) | 1.842 | 70.4 | 74.6 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 2.973 (1.867–4.080) | 0.201 (0.184–0.219) | 0.503 | 67.6 | 69.3 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 12.112 (10.725–13.500) | 9.705 (0.774–18.637) | 24.263 | 125.6 | 130.2 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 17,290.272 (14,407.246–20,173.298) | 43.573 (39.099–48.046) | 10.594 | 131.6 | 90.1 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 1,982.231 (1,526.451–2,438.010) | 15.292 (13.342–17.242) | 3.718 | 131.3 | 136.2 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 2,559.716 (2,509.425–2,610.008) | 13.685 (13.182–14.188) | 3.327 | 180.5 | 182.1 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 7,579.023 (6,534.596–8,623.449) | 74.915 (57.477–92.352) | 1.541 | 528.2 | 511.1 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 368.033 (178.549–557.517) | 32.247 (31.420–33.074) | 0.663 | 321.5 | 324.8 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 404.074 (217.815–590.332) | 18.597 (18.021–19.173) | 0.383 | 523.0 | 525.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 12.897 (11.876–13.919) | 129.636 (127.688–131.584) | 432.120 | 91.3 | 148.5 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 16.483 (13.953–19.014) | 155.776 (141.580–169.973) | 519.255 | 92.5 | 148.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 16.433 (15.657–17.210) | 257.562 (256.169–258.955) | 858.540 | 128.2 | 182.9 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 383.244 (311.070–455.418) | 5.084 (4.662–5.505) | 0.083 | 193.3 | 206.2 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 777.026 (399.643–1,154.409) | 4.175 (2.540–5.810) | 0.068 | 200.8 | 208.3 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 648.308 (320.404–976.211) | 22.773 (4.563–40.984) | 0.370 | 200.0 | 205.2 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 6,991.370 (6,009.731–7,973.009) | 14.843 (14.088–15.598) | 0.126 | 369.9 | 392.5 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 7,662.274 (4,237.035–11,087.512) | 20.340 (14.748–25.932) | 0.172 | 357.3 | 344.4 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 4,660.921 (4,117.348–5,204.494) | 4.611 (3.906–5.316) | 0.039 | 295.2 | 284.8 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 1,590.373 (1,522.808–1,657.937) | 14.430 (13.199–15.660) | 0.121 | 489.5 | 594.6 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 1,539.005 (1,097.904–1,980.107) | 45.467 (20.137–70.797) | 0.382 | 537.6 | 543.2 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 486.782 (412.043–561.521) | 9.156 (7.409–10.903) | 0.077 | 396.7 | 380.0 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 1,995.534 (544.482–3,446.585) | 11.127 (9.748–12.506) | 0.278 | 622.5 | 659.9 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 574.977 (445.141–704.812) | 13.825 (11.483–16.167) | 0.346 | 622.4 | 630.8 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 188.696 (185.649–191.742) | 6.369 (6.139–6.599) | 0.159 | 406.4 | 407.3 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 210.774 (207.448–214.100) | 1.102 (0.956–1.248) | 0.114 | 107.8 | 112.9 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 81.127 (75.822–86.432) | 0.622 (0.548–0.696) | 0.064 | 108.9 | 113.6 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 64.755 (62.898–66.613) | 0.727 (0.643–0.810) | 0.075 | 144.3 | 145.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 4,920.844 (3,572.310–6,269.378) | 3.085 (2.930–3.239) | 0.066 | 327.7 | 337.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 90.103 (86.551–93.654) | 1.558 (1.304–1.811) | 0.033 | 266.6 | 277.7 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 3,518.768 (3,267.821–3,769.714) | 1.193 (1.128–1.258) | 0.025 | 320.7 | 320.8 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 23.610 (11.645–35.576) | 1.252 (0.778–1.726) | 0.011 | 79.9 | 86.3 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 12.387 (7.234–17.539) | 1.337 (1.320–1.354) | 0.012 | 80.0 | 86.1 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 7.314 (7.287–7.341) | 1.508 (1.277–1.740) | 0.013 | 134.6 | 135.1 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 532.309 (309.981–754.638) | 7.123 (6.438–7.807) | 0.234 | 147.7 | 148.2 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 10.077 (8.657–11.496) | 4.109 (3.974–4.245) | 0.135 | 114.9 | 115.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 12.793 (11.926–13.659) | 4.584 (4.489–4.679) | 0.150 | 170.9 | 177.5 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 30,043.891 (26,150.195–33,937.587) | 7.292 (6.916–7.668) | 0.010 | 434.6 | 434.9 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 57.552 (52.785–62.319) | 19.190 (9.687–28.694) | 0.027 | 331.2 | 342.2 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 40,595.880 (33,675.451–47,516.309) | 3.519 (2.955–4.082) | 0.005 | 404.9 | 334.1 |

## Data and split notes

Controls: training mean or class priors for the original numeric splits, item means for movies, prevalence for anomaly detection, persistence for electricity, BM25 for SciFact, historical popularity for Amazon and weekly repetition for M5.

- **cancer**: wdbc-1995; stratified 80/20. test_matches: 0
- **concrete**: uci-165; random 80/20. test_matches: 6
- **bike**: hour-2011-2012; chronological 80/20 · stable order, boundary ties in test. test_matches: 15
- **housing**: handson-ml2; random 80/20. test_matches: 0
- **bank**: bank-full; stratified 80/20. test_matches: 5
- **fraud**: mlg-ulb-2013; chronological 80/20 · stable order, boundary ties in test. test_matches: 0
- **har**: uci-har-v1; official participant split (train followed by test). test_matches: 0
- **cover**: uci-31; stratified 80/20. test_matches: 0
- **fashion**: fashion-mnist-2017; official train / t10k (source ordinals concatenated). test_matches: 0
- **news**: 20news-bydate; official by-date split · headers, footers and quotes removed. test_matches: 206
- **imdb**: acl-imdb-v1; official labelled reviews · unlabelled pool excluded. test_matches: 123
- **movies**: ml-100k; official u1.base / u1.test (source ordinals concatenated). test_matches: 0
- **adult**: uci-2; official.
- **ames**: kaggle; labelled train.csv only, shuffled 80/20.
- **ecg**: ecg5000; official beats; not patient disjoint.
- **energy**: uci-242; 5 geometry folds, first five design columns.
- **thyroid**: adbench-classical-2; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07898351648351648
- **shuttle**: adbench-classical-32; 80/20 by unique vector; unlabelled mixture. prevalence: 0.07444749974539158
- **veterans**: sksurv-0.25.0; 5 stratified subject folds; mirrored comparable training pairs. training_subjects: 109
- **electricity**: openml-151-v1; 1000 warmup; predict then update each row, rolling 1000.
- **digits**: sklearn-1.8.0; full-set clustering; labels only for ARI.
- **mnist**: openml-554-v1; official 60k/10k, labels only for ARI.
- **cifar**: cifar-10-binary; five official training batches / test batch; 8x8 RGB averages.
- **esc**: esc-50-33c8ce9; five supplied folds; source-disjoint training; log band power.
  - fold1: 0 training clips excluded for shared sources.
  - fold2: 2 training clips excluded for shared sources.
  - fold3: 2 training clips excluded for shared sources.
  - fold4: 3 training clips excluded for shared sources.
  - fold5: 2 training clips excluded for shared sources.
- **mol**: ogbg-molhiv; official scaffold split, atom counts only; no bonds. unused_valid: 4113
- **arxiv**: ogbn-arxiv; official time split, node features only; no citation edges. unused_valid: 29799
- **beir**: scifact; SciFact test queries vs full corpus; zero shot.
- **credit**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.08072908198107379, test_rate: 0.08072776937710356
- **ieee**: kaggle; chronological by TransactionDT; ties held out. boundary: 12192842, train_rate: 0.03513528959784604, test_rate: 0.034408893479751755
- **porto**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.036447143766183854, test_rate: 0.036449014221751806
- **santander**: kaggle; stratified labelled 80/20; original test order. train_rate: 0.1004875, test_rate: 0.1005
- **olist**: brazilian-ecommerce; purchase time 80/10/10; delivered by train cutoff, completed test orders. incomplete: 2971, embargoed: 2124, returning_test: 182, train_until: 2018-05-24 18:04:31, test_from: 2018-07-18 10:33:46
- **rossmann**: kaggle; final 42 days; positive sales scored, supplied closures predict zero. cutoff: 2015-06-20, excluded_zero: 6548
- **amazon**: amazon-2023-all-beauty; All_Beauty; 90 days from 2023-06-01 UTC, all prior parent products. users: 1370, cold_users: 1356, repeats: 1, unseen_pairs: 179
- **m5**: kaggle; d_1914–1941; 12 levels, 28-day dollar weights, history-only scales.
- **taxi**: yellow-2024-01; Jan 25–31 pickup holdout; training labels end before Jan 25. raw_rows: 2964624, excluded_pickup_outside_month: 18, excluded_invalid: 886, excluded_embargo: 673, queries_with_unseen_pickup_zone: 0, pickup_time_median_mae: 7.41355931364508
