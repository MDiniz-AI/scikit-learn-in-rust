# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `58fdd63583d8acd680381343c1a6b5de8916e24d` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 45 / 0 / 26 | 59 / 0 / 12 |
| All (71) | Fit | 46 / 0 / 25 | 63 / 0 / 8 |
| All (71) | Peak worker RSS | 66 / 0 / 5 | 45 / 0 / 26 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 45 / 0 / 25 | 58 / 0 / 12 |
| Without Taxi (70) | Fit | 45 / 0 / 25 | 62 / 0 / 8 |
| Without Taxi (70) | Peak worker RSS | 65 / 0 / 5 | 44 / 0 / 26 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 28 / 28 | 70 / 55 / 38 |
| Without Taxi | 70 | 57 / 28 / 28 | 69 / 54 / 37 |
| ExtraTreesClassifier | 6 | 2 / 1 / 1 | 6 / 6 / 4 |
| ExtraTreesRegressor | 3 | 2 / 1 / 1 | 3 / 3 / 2 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 2 / 2 |
| HistGradientBoostingClassifier | 4 | 4 / 1 / 1 | 4 / 2 / 1 |
| HistGradientBoostingRegressor | 3 | 3 / 1 / 1 | 3 / 1 / 0 |
| IsolationForest | 6 | 3 / 0 / 0 | 6 / 4 / 2 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 1 |
| LogisticRegression | 16 | 11 / 7 / 7 | 16 / 13 / 10 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 1 |
| Ridge | 15 | 15 / 10 / 10 | 14 / 9 / 7 |
| RidgeClassifier | 8 | 8 / 5 / 5 | 8 / 8 / 8 |
| TfidfTransformer | 1 | 1 / 0 / 0 | 1 / 1 / 0 |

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
| Response (ms) | shuttle · IsolationForest (64 trees) seed42 | 36.456 | 28.177 | 8.280 |
| Response (ms) | mnist · KMeans pixels | 12.309 | 4.239 | 8.070 |
| Response (ms) | cover · LogisticRegression | 16.511 | 9.918 | 6.593 |
| Response (ms) | shuttle · IsolationForest (64 trees) seed43 | 32.471 | 27.062 | 5.409 |
| Response (ms) | arxiv · RidgeClassifier | 13.545 | 9.383 | 4.162 |
| Fit (ms) | cover · LogisticRegression | 14,477.514 | 11,480.395 | 2,997.120 |
| Fit (ms) | har · HistGradientBoostingClassifier | 4,925.915 | 3,571.508 | 1,354.406 |
| Fit (ms) | ieee · LogisticRegression | 2,030.193 | 1,057.448 | 972.744 |
| Fit (ms) | mnist · KMeans pixels | 1,538.120 | 1,018.101 | 520.019 |
| Fit (ms) | har · LogisticRegression | 905.391 | 495.461 | 409.930 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 625.938 | 437.156 | 188.781 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 557.797 | 400.281 | 157.516 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 528.406 | 436.766 | 91.641 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 376.531 | 299.000 | 77.531 |
| Peak worker RSS (MiB) | imdb · MultinomialNB | 194.359 | 189.141 | 5.219 |

### Which joint wins repeated?

Each screen compares its own candidate with the named reference. Both means the same dataset, model and variant met all four conditions in both screens. Timing variation can change membership.

| Reference | Prior | Current | Both | Prior only | Current only |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 24 | 28 | 21 | 3 | 7 |
| Old Rust | 32 | 38 | 19 | 13 | 19 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.434 / 0.360 / 1.547 | 0.014 / 0.007 / 0.064 | 63.5 / 63.4 / 119.0 | 1.21× / 1.89× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 5.427 / 2.211 / 16.824 | 0.283 / 0.089 / 1.073 | 64.2 / 64.0 / 127.6 | 2.45× / 3.19× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 5.373 / 4.422 / 13.141 | 0.045 / 0.110 / 0.207 | 63.3 / 63.8 / 127.4 | 1.21× / 0.41× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.059 / 0.051 / 0.443 | 0.039 / 0.012 / 0.053 | 63.4 / 63.0 / 119.3 | 1.16× / 3.19× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 28.315 / 25.285 / 35.504 | 1.224 / 0.522 / 1.580 | 66.8 / 67.8 / 132.2 | 1.12× / 2.35× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 4.821 / 3.740 / 11.954 | 0.218 / 0.258 / 0.440 | 62.9 / 62.9 / 128.1 | 1.29× / 0.85× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.416 / 0.367 / 1.089 | 0.021 / 0.020 / 0.140 | 65.3 / 64.8 / 121.8 | 1.13× / 1.08× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 5.727 / 5.853 / 2.200 | 0.139 / 0.190 / 0.115 | 84.0 / 83.6 / 136.8 | 0.98× / 0.73× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 249.452 / 233.984 / 231.928 | 18.510 / 5.289 / 5.450 | 97.7 / 88.4 / 170.8 | 1.07× / 3.50× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 58.226 / 48.854 / 33.623 | 0.415 / 0.400 / 1.902 | 65.2 / 65.8 / 128.7 | 1.19× / 1.04× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 0.774 / 0.971 / 1.480 | 0.043 / 0.037 / 0.163 | 67.4 / 68.8 / 122.9 | 0.80× / 1.17× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 845.688 / 758.781 / 734.689 | 35.745 / 11.466 / 30.199 | 105.3 / 97.0 / 179.5 | 1.11× / 3.12× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 87.959 / 67.824 / 53.727 | 1.173 / 1.229 / 5.301 | 70.1 / 70.1 / 130.5 | 1.30× / 0.95× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 22.567 / 17.907 / 12.960 | 0.323 / 0.345 / 0.267 | 99.4 / 101.0 / 137.5 | 1.26× / 0.93× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 1,536.307 / 570.727 / 635.055 | 39.389 / 16.771 / 28.118 | 114.0 / 111.5 / 173.8 | 2.69× / 2.35× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 817.630 / 601.024 / 442.183 | 2.940 / 2.396 / 16.330 | 105.5 / 103.2 / 154.6 | 1.36× / 1.23× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 173.385 / 120.326 / 90.917 | 1.489 / 0.969 / 0.833 | 212.5 / 201.5 / 202.4 | 1.44× / 1.54× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 8,931.107 / 1,879.004 / 4,092.877 | 351.475 / 96.475 / 103.716 | 226.3 / 218.9 / 279.7 | 4.75× / 3.64× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 1,849.364 / 1,630.820 / 1,335.767 | 23.906 / 23.525 / 44.303 | 230.5 / 230.8 / 278.5 | 1.13× / 1.02× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 4,490.637 / 905.391 / 495.461 | 11.054 / 1.635 / 1.488 | 152.6 / 144.7 / 167.6 | 4.96× / 6.76× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 793.213 / 436.243 / 499.593 | 17.234 / 11.947 / 12.207 | 156.7 / 156.1 / 200.6 | 1.82× / 1.44× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 4,884.782 / 4,925.915 / 3,571.508 | 10.840 / 13.261 / 44.409 | 158.6 / 158.2 / 202.7 | 0.99× / 0.82× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 56,589.396 / 14,477.514 / 11,480.395 | 49.761 / 16.511 / 9.918 | 536.8 / 528.4 / 436.8 | 3.91× / 3.01× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 40,465.134 / 159.600 / 205.253 | 12.944 / 3.820 / 3.106 | 1578.2 / 918.9 / 1291.7 | 253.54× / 3.39× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 5.944 / 5.981 / 9.552 | 19.217 / 7.743 / 5.573 | 119.4 / 118.5 / 158.3 | 0.99× / 2.48× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 7.073 / 6.084 / 6.142 | 17.133 / 15.559 / 13.148 | 220.8 / 194.4 / 189.1 | 1.16× / 1.10× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 97.905 / 85.618 / 23.844 | 0.128 / 0.119 / 0.070 | 71.8 / 71.5 / 126.0 | 1.14× / 1.07× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 78.600 / 49.975 / 40.692 | 0.971 / 0.604 / 0.716 | 144.9 / 136.8 / 160.9 | 1.57× / 1.61× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 6.852 / 5.118 / 1.428 | 0.044 / 0.033 / 0.065 | 69.8 / 69.6 / 126.0 | 1.34× / 1.32× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 6.735 / 4.453 / 15.490 | 6.613 / 3.969 / 4.618 | 73.9 / 74.0 / 134.7 | 1.51× / 1.67× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.102 / 0.045 / 0.627 | 0.007 / 0.009 / 0.089 | 63.3 / 63.9 / 119.5 | 1.85× / 1.12× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 1.635 / 1.284 / 97.254 | 6.775 / 6.393 / 8.856 | 63.2 / 63.3 / 129.0 | 1.04× / 1.12× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 1.445 / 1.569 / 57.111 | 34.549 / 33.458 / 28.177 | 69.9 / 69.8 / 135.9 | 1.09× / 1.01× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 3.222 / 2.908 / 3.011 | 0.008 / 0.009 / 0.092 | 66.8 / 66.5 / 120.8 | 1.02× / 1.02× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 249.418 / 185.548 / 5,495.086 | 61.375 / 44.963 / 2,371.801 | 65.9 / 65.9 / 111.0 | 1.34× / 1.37× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 206.548 / 173.926 / 5,411.353 | 47.039 / 39.389 / 2,356.813 | 64.5 / 64.3 / 108.9 | 1.19× / 1.19× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 8.218 / 4.167 / 2.925 | 0.311 / 0.144 / 0.141 | 66.2 / 66.2 / 129.4 | 1.97× / 1.97× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 9,882.053 / 1,538.120 / 1,018.101 | 60.290 / 12.309 / 4.239 | 902.7 / 903.7 / 912.4 | 6.42× / 4.90× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 178.292 / 85.238 / 64.339 | 0.856 / 0.462 / 0.376 | 98.5 / 98.8 / 160.4 | 2.09× / 1.85× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 1,921.789 / 14.152 / 29.080 | 2.116 / 0.960 / 0.860 | 398.1 / 245.7 / 366.4 | 135.80× / 2.21× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 19.218 / 0.663 / 1.587 | 0.157 / 0.087 / 0.113 | 75.4 / 67.3 / 126.1 | 29.25× / 1.79× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 4,298.643 / 807.800 / 672.982 | 23.265 / 7.614 / 6.397 | 132.2 / 138.0 / 184.0 | 5.32× / 3.06× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 2,435.170 / 42.880 / 65.813 | 22.488 / 13.545 / 9.383 | 531.6 / 329.0 / 527.3 | 56.79× / 1.66× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 9.284 / 8.893 / 7.208 | 106.424 / 94.659 / 102.827 | 148.1 / 148.7 / 183.7 | 1.04× / 1.12× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 219.183 / 146.314 / 152.130 | 1.947 / 1.307 / 2.055 | 216.0 / 206.3 / 209.6 | 1.50× / 1.49× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 2,836.112 / 2,030.193 / 1,057.448 | 6.741 / 6.281 / 3.140 | 403.8 / 376.5 / 299.0 | 1.40× / 1.07× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 514.432 / 290.870 / 189.470 | 7.999 / 4.331 / 3.484 | 605.5 / 557.8 / 400.3 | 1.77× / 1.85× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 350.691 / 133.569 / 78.761 | 7.895 / 3.969 / 2.315 | 662.9 / 625.9 / 437.2 | 2.63× / 1.99× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 31.637 / 26.580 / 27.303 | 0.266 / 0.198 / 0.298 | 111.7 / 117.3 / 146.2 | 1.19× / 1.34× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 1,691.984 / 75.144 / 1,024.881 | 1.147 / 1.123 / 0.452 | 338.1 / 295.4 / 321.2 | 22.52× / 1.02× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 2.716 / 2.754 / 5.680 | 0.764 / 0.567 / 0.590 | 86.4 / 85.5 / 135.3 | 0.99× / 1.35× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 165.803 / 3.994 / 7.514 | 4.223 / 1.459 / 2.963 | 148.8 / 115.8 / 178.7 | 41.51× / 2.89× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 26,471.131 / 29.933 / 28,919.191 | 6.331 / 6.267 / 2.317 | 435.3 / 342.1 / 406.2 | 884.35× / 1.01× |

## Memory above the start of each phase

MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. Increase is the median of each round’s peak minus its own starting RSS. Query starts after fitting, so retained memory can reduce the apparent increase. Short peaks can escape sampling. Online updates and predictions share one replay and have no separate phase measurements.

| Case | Fit peak | Fit increase | Query peak | Query increase |
|---|---:|---:|---:|---:|
| cancer · LogisticRegression | 63.19 / 62.97 / 118.92 | 0.72 / 0.80 / 0.44 | 63.55 / 63.39 / 118.97 | 0.28 / 0.34 / 0.03 |
| cancer · ExtraTreesClassifier (32 trees) | 63.80 / 63.75 / 127.53 | 1.50 / 1.48 / 0.92 | 64.25 / 64.02 / 127.61 | 0.22 / 0.12 / 0.05 |
| cancer · HistGradientBoostingClassifier | 63.05 / 63.56 / 127.36 | 0.98 / 1.08 / 0.83 | 63.30 / 63.80 / 127.42 | 0.11 / 0.12 / 0.05 |
| concrete · Ridge | 63.16 / 62.64 / 119.17 | 0.55 / 0.53 / 0.17 | 63.42 / 62.97 / 119.27 | 0.16 / 0.22 / 0.05 |
| concrete · ExtraTreesRegressor (32 trees) | 65.56 / 65.62 / 130.98 | 2.97 / 3.12 / 4.19 | 66.83 / 67.75 / 132.22 | 0.19 / 0.16 / 0.03 |
| concrete · HistGradientBoostingRegressor | 62.67 / 62.69 / 128.06 | 0.84 / 0.88 / 1.03 | 62.91 / 62.94 / 128.08 | 0.08 / 0.09 / 0.03 |
| bike · Ridge | 64.08 / 64.44 / 120.78 | 1.94 / 1.97 / 0.36 | 65.33 / 64.75 / 121.83 | 0.16 / 0.22 / 0.09 |
| bike · Ridge calendar | 82.03 / 81.25 / 136.70 | 9.48 / 9.59 / 8.12 | 83.98 / 83.56 / 136.80 | 1.70 / 1.78 / 0.06 |
| bike · ExtraTreesRegressor (32 trees) | 81.19 / 80.08 / 158.62 | 18.78 / 17.83 / 32.08 | 97.70 / 88.39 / 170.84 | 0.17 / 0.27 / 0.12 |
| bike · HistGradientBoostingRegressor | 64.59 / 64.78 / 128.56 | 2.31 / 2.33 / 1.45 | 65.20 / 65.84 / 128.67 | 0.12 / 0.16 / 0.09 |
| housing · Ridge | 67.12 / 66.67 / 121.92 | 2.97 / 2.75 / 1.22 | 67.42 / 68.75 / 122.91 | 0.16 / 0.19 / 0.03 |
| housing · ExtraTreesRegressor (32 trees) | 85.02 / 84.22 / 168.38 | 21.39 / 20.00 / 39.81 | 105.33 / 97.05 / 179.48 | 0.20 / 0.27 / 0.03 |
| housing · HistGradientBoostingRegressor | 67.64 / 67.56 / 130.47 | 3.38 / 3.61 / 1.56 | 70.09 / 70.11 / 130.50 | 0.19 / 0.16 / 0.03 |
| bank · LogisticRegression | 95.70 / 96.12 / 136.92 | 16.39 / 16.17 / 1.02 | 99.44 / 101.03 / 137.53 | 3.64 / 3.73 / 0.03 |
| bank · ExtraTreesClassifier (32 trees) | 106.02 / 102.97 / 169.28 | 26.44 / 23.53 / 25.22 | 114.00 / 111.50 / 173.75 | 3.67 / 3.70 / 1.20 |
| bank · HistGradientBoostingClassifier | 99.28 / 99.11 / 151.08 | 19.58 / 19.78 / 6.66 | 105.55 / 103.22 / 154.58 | 3.61 / 3.66 / 0.03 |
| fraud · LogisticRegression | 193.08 / 196.38 / 202.11 | 62.84 / 66.44 / 14.64 | 212.52 / 201.47 / 202.38 | 13.67 / 4.36 / 0.25 |
| fraud · ExtraTreesClassifier (32 trees) | 205.06 / 199.47 / 271.09 | 74.50 / 68.91 / 75.69 | 226.34 / 218.88 / 279.67 | 13.23 / 13.28 / 6.58 |
| fraud · HistGradientBoostingClassifier | 207.27 / 213.09 / 273.80 | 76.39 / 82.23 / 78.73 | 230.45 / 230.81 / 278.50 | 13.19 / 13.23 / 0.03 |
| har · LogisticRegression | 139.58 / 139.56 / 166.31 | 33.20 / 33.14 / 3.42 | 152.61 / 144.72 / 167.59 | 12.97 / 5.09 / 0.08 |
| har · ExtraTreesClassifier (32 trees) | 142.70 / 142.14 / 192.94 | 36.36 / 36.11 / 21.94 | 156.67 / 156.08 / 200.58 | 12.81 / 13.00 / 6.70 |
| har · HistGradientBoostingClassifier | 144.20 / 144.45 / 202.69 | 37.95 / 38.36 / 31.83 | 158.61 / 158.17 / 181.12 | 12.83 / 12.84 / 12.81 |
| cover · LogisticRegression | 516.59 / 516.92 / 423.94 | 208.08 / 208.17 / 58.03 | 536.83 / 528.41 / 436.77 | 102.94 / 11.42 / 12.81 |
| fashion · RidgeClassifier | 1578.17 / 858.77 / 1291.59 | 1096.77 / 377.44 / 753.77 | 1458.97 / 918.89 / 1291.67 | 120.44 / 60.06 / 0.05 |
| news · MultinomialNB | 113.33 / 112.38 / 155.25 | 31.34 / 31.45 / 27.91 | 119.36 / 118.45 / 158.28 | 5.95 / 6.02 / 3.03 |
| imdb · MultinomialNB | 220.14 / 193.98 / 188.67 | 81.05 / 55.06 / 3.27 | 220.84 / 194.36 / 189.14 | 0.64 / 0.31 / 0.47 |
| movies · Ridge | 71.41 / 71.25 / 125.94 | 6.48 / 6.56 / 5.16 | 71.75 / 71.50 / 126.02 | 0.27 / 0.17 / 0.03 |
| adult · LogisticRegression | 131.19 / 130.97 / 160.89 | 29.36 / 28.95 / 1.77 | 144.86 / 136.80 / 160.92 | 13.61 / 5.75 / 0.03 |
| ames · Ridge | 69.50 / 69.33 / 125.97 | 4.66 / 4.66 / 4.61 | 69.75 / 69.61 / 126.03 | 0.16 / 0.19 / 0.03 |
| ecg · ExtraTreesClassifier (32 trees) | 68.72 / 68.84 / 132.25 | 2.08 / 2.06 / 1.05 | 73.91 / 74.03 / 134.73 | 5.00 / 5.05 / 2.45 |
| energy · Ridge fold1 | 62.48 / 63.14 / 118.62 | 0.72 / 0.75 / 0.17 | 62.69 / 63.34 / 118.72 | 0.12 / 0.12 / 0.06 |
| energy · Ridge fold2 | 62.89 / 63.11 / 119.42 | 0.72 / 0.73 / 0.17 | 63.12 / 63.33 / 119.48 | 0.14 / 0.12 / 0.03 |
| energy · Ridge fold3 | 62.55 / 62.94 / 118.88 | 0.72 / 0.80 / 0.20 | 62.77 / 63.14 / 118.95 | 0.12 / 0.11 / 0.03 |
| energy · Ridge fold4 | 63.06 / 63.70 / 118.88 | 0.70 / 0.84 / 0.16 | 63.28 / 63.89 / 118.97 | 0.12 / 0.11 / 0.05 |
| energy · Ridge fold5 | 63.11 / 62.66 / 119.11 | 0.72 / 0.80 / 0.17 | 63.31 / 62.84 / 119.17 | 0.12 / 0.11 / 0.03 |
| thyroid · IsolationForest (64 trees) seed42 | 62.91 / 63.00 / 128.77 | 0.91 / 1.02 / 1.95 | 63.12 / 63.22 / 128.95 | 0.16 / 0.16 / 0.12 |
| thyroid · IsolationForest (64 trees) seed43 | 62.89 / 62.88 / 128.41 | 0.72 / 0.92 / 1.53 | 63.20 / 63.08 / 128.58 | 0.16 / 0.14 / 0.12 |
| thyroid · IsolationForest (64 trees) seed44 | 63.00 / 63.12 / 127.91 | 0.88 / 0.77 / 1.69 | 63.22 / 63.34 / 128.08 | 0.16 / 0.14 / 0.12 |
| shuttle · IsolationForest (64 trees) seed42 | 68.98 / 68.91 / 133.78 | 3.47 / 3.58 / 4.41 | 69.88 / 69.84 / 135.94 | 0.83 / 0.88 / 0.05 |
| shuttle · IsolationForest (64 trees) seed43 | 68.38 / 69.14 / 133.94 | 3.55 / 3.55 / 4.17 | 69.36 / 69.44 / 135.42 | 0.92 / 0.23 / 0.06 |
| shuttle · IsolationForest (64 trees) seed44 | 68.55 / 68.73 / 133.75 | 3.45 / 3.56 / 4.11 | 69.52 / 69.72 / 135.53 | 0.91 / 0.91 / 0.05 |
| veterans · LogisticRegression fold1 | 64.84 / 65.31 / 120.62 | 2.16 / 2.36 / 0.69 | 66.50 / 65.52 / 120.75 | 0.16 / 0.14 / 0.03 |
| veterans · LogisticRegression fold2 | 65.36 / 65.56 / 120.34 | 2.03 / 2.52 / 0.55 | 66.80 / 65.98 / 120.66 | 0.14 / 0.14 / 0.03 |
| veterans · LogisticRegression fold3 | 64.92 / 65.42 / 120.06 | 2.30 / 2.28 / 0.42 | 66.50 / 65.64 / 120.09 | 0.14 / 0.14 / 0.03 |
| veterans · LogisticRegression fold4 | 64.62 / 65.08 / 119.67 | 2.23 / 2.47 / 0.45 | 64.86 / 65.30 / 119.72 | 0.14 / 0.14 / 0.03 |
| veterans · LogisticRegression fold5 | 64.70 / 65.84 / 119.88 | 2.28 / 2.47 / 0.73 | 64.97 / 66.47 / 119.92 | 0.14 / 0.14 / 0.03 |
| digits · KMeans seed42 | 65.02 / 65.36 / 129.30 | 1.70 / 1.78 / 1.42 | 65.30 / 65.61 / 129.36 | 0.19 / 0.17 / 0.03 |
| digits · KMeans seed43 | 65.03 / 65.09 / 128.86 | 1.73 / 1.80 / 1.30 | 66.16 / 65.34 / 129.14 | 1.05 / 0.17 / 0.05 |
| digits · KMeans seed44 | 65.06 / 65.05 / 129.09 | 1.67 / 1.78 / 1.28 | 65.34 / 66.22 / 129.16 | 0.20 / 1.08 / 0.03 |
| mnist · KMeans pixels | 842.11 / 842.69 / 911.91 | 361.86 / 361.75 / 365.70 | 902.66 / 903.72 / 912.44 | 60.06 / 59.97 / 0.03 |
| mnist · KMeans PCA32 | 95.25 / 95.78 / 159.97 | 16.19 / 16.91 / 15.16 | 98.50 / 98.81 / 160.39 | 2.67 / 2.66 / 0.03 |
| cifar · RidgeClassifier | 381.56 / 230.72 / 366.34 | 231.50 / 80.59 / 159.97 | 398.09 / 245.66 / 366.44 | 14.89 / 14.88 / 0.08 |
| esc · RidgeClassifier fold1 | 70.50 / 66.92 / 125.56 | 7.11 / 3.45 / 4.77 | 70.78 / 67.19 / 125.62 | 0.22 / 0.20 / 0.06 |
| esc · RidgeClassifier fold2 | 70.70 / 66.95 / 125.08 | 7.12 / 3.34 / 4.78 | 71.48 / 67.22 / 125.22 | 0.22 / 0.20 / 0.06 |
| esc · RidgeClassifier fold3 | 71.11 / 67.05 / 125.23 | 7.09 / 3.42 / 4.75 | 75.38 / 67.33 / 125.33 | 0.22 / 0.20 / 0.06 |
| esc · RidgeClassifier fold4 | 70.30 / 66.69 / 124.80 | 7.06 / 3.44 / 4.75 | 70.58 / 66.97 / 124.91 | 0.22 / 0.20 / 0.09 |
| esc · RidgeClassifier fold5 | 70.55 / 66.88 / 126.02 | 7.06 / 3.45 / 5.42 | 70.86 / 67.16 / 126.11 | 0.23 / 0.20 / 0.06 |
| mol · ExtraTreesClassifier (32 trees) | 132.20 / 131.80 / 182.75 | 36.58 / 35.41 / 21.69 | 118.03 / 138.00 / 184.05 | 7.81 / 4.00 / 0.86 |
| arxiv · RidgeClassifier | 528.50 / 321.77 / 524.28 | 329.16 / 122.53 / 268.58 | 531.61 / 329.03 / 527.28 | 0.22 / 0.27 / 0.05 |
| beir · TfidfTransformer | 91.14 / 92.34 / 128.84 | 22.08 / 23.69 / 11.94 | 148.12 / 148.66 / 183.67 | 54.97 / 54.83 / 54.66 |
| credit · LogisticRegression | 194.94 / 194.95 / 205.52 | 63.16 / 64.11 / 17.97 | 215.95 / 206.33 / 209.61 | 13.33 / 5.12 / 0.03 |
| ieee · LogisticRegression | 370.16 / 370.36 / 295.52 | 143.03 / 143.23 / 11.81 | 403.77 / 376.53 / 299.00 | 32.64 / 5.42 / 2.56 |
| porto · LogisticRegression | 551.95 / 552.41 / 397.00 | 223.62 / 224.09 / 12.34 | 605.53 / 557.80 / 400.28 | 53.52 / 5.31 / 2.30 |
| santander · LogisticRegression | 597.75 / 621.05 / 434.50 | 389.02 / 251.77 / 8.36 | 662.92 / 625.94 / 437.16 | 61.45 / 4.81 / 0.69 |
| olist · LogisticRegression | 108.31 / 109.75 / 145.62 | 23.67 / 24.94 / 4.30 | 111.66 / 117.33 / 146.25 | 2.70 / 2.80 / 0.03 |
| rossmann · Ridge | 328.38 / 283.48 / 321.11 | 179.09 / 134.03 / 114.97 | 338.08 / 295.44 / 321.19 | 9.62 / 8.77 / 0.03 |
| amazon · Ridge | 80.44 / 80.03 / 134.78 | 7.08 / 7.03 / 5.58 | 86.41 / 85.52 / 135.30 | 5.33 / 5.39 / 0.48 |
| m5 · Ridge | 148.36 / 115.64 / 171.97 | 53.38 / 20.44 / 20.30 | 148.80 / 115.83 / 178.66 | 0.14 / 0.11 / 6.58 |
| taxi · Ridge | 435.34 / 330.69 / 406.16 | 242.91 / 138.64 / 157.19 | 422.02 / 342.06 / 383.44 | 38.02 / 10.98 / 26.83 |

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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 587.8 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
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
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.434 (0.433–0.435) | 0.014 (0.007–0.022) | 0.124 | 63.2 | 63.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.360 (0.327–0.393) | 0.007 (0.005–0.010) | 0.066 | 63.0 | 63.4 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.547 (1.475–1.619) | 0.064 (0.056–0.072) | 0.562 | 118.9 | 119.0 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 5.427 (5.327–5.526) | 0.283 (0.246–0.320) | 2.483 | 63.8 | 64.2 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 2.211 (1.992–2.430) | 0.089 (0.075–0.102) | 0.777 | 63.8 | 64.0 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 16.824 (16.204–17.444) | 1.073 (1.006–1.140) | 9.411 | 127.5 | 127.6 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 5.373 (5.135–5.610) | 0.045 (0.041–0.049) | 0.395 | 63.0 | 63.3 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 4.422 (4.364–4.481) | 0.110 (0.050–0.171) | 0.966 | 63.6 | 63.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 13.141 (12.859–13.424) | 0.207 (0.192–0.222) | 1.817 | 127.4 | 127.4 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.059 (0.041–0.078) | 0.039 (0.005–0.073) | 0.190 | 63.2 | 63.4 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.051 (0.034–0.069) | 0.012 (0.003–0.022) | 0.059 | 62.6 | 63.0 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.443 (0.367–0.520) | 0.053 (0.045–0.061) | 0.256 | 119.2 | 119.3 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 28.315 (28.032–28.598) | 1.224 (1.100–1.348) | 5.943 | 65.6 | 66.8 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 25.285 (25.067–25.503) | 0.522 (0.472–0.571) | 2.532 | 65.6 | 67.8 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 35.504 (35.265–35.743) | 1.580 (1.497–1.663) | 7.669 | 131.0 | 132.2 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 4.821 (4.777–4.865) | 0.218 (0.164–0.273) | 1.060 | 62.7 | 62.9 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.740 (3.694–3.786) | 0.258 (0.187–0.328) | 1.251 | 62.7 | 62.9 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 11.954 (11.725–12.183) | 0.440 (0.370–0.511) | 2.136 | 128.1 | 128.1 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.416 (0.386–0.446) | 0.021 (0.019–0.024) | 0.006 | 64.1 | 65.3 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.367 (0.363–0.370) | 0.020 (0.018–0.022) | 0.006 | 64.4 | 64.8 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.089 (0.958–1.220) | 0.140 (0.092–0.187) | 0.040 | 120.8 | 121.8 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 5.727 (5.687–5.768) | 0.139 (0.128–0.150) | 0.040 | 82.0 | 84.0 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 5.853 (5.830–5.875) | 0.190 (0.148–0.232) | 0.055 | 81.2 | 83.6 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 2.200 (2.189–2.211) | 0.115 (0.104–0.127) | 0.033 | 136.7 | 136.8 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 249.452 (235.967–262.936) | 18.510 (18.318–18.701) | 5.325 | 81.2 | 97.7 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 233.984 (231.572–236.397) | 5.289 (5.269–5.309) | 1.522 | 80.1 | 88.4 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 231.928 (225.657–238.200) | 5.450 (5.266–5.634) | 1.568 | 158.6 | 170.8 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 58.226 (58.178–58.275) | 0.415 (0.376–0.455) | 0.120 | 64.6 | 65.2 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 48.854 (46.855–50.853) | 0.400 (0.366–0.435) | 0.115 | 64.8 | 65.8 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 33.623 (33.174–34.073) | 1.902 (1.900–1.903) | 0.547 | 128.6 | 128.7 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 0.774 (0.762–0.787) | 0.043 (0.035–0.052) | 0.011 | 67.1 | 67.4 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 0.971 (0.807–1.135) | 0.037 (0.035–0.039) | 0.009 | 66.7 | 68.8 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.480 (1.373–1.588) | 0.163 (0.120–0.205) | 0.039 | 121.9 | 122.9 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 845.688 (833.731–857.644) | 35.745 (35.590–35.899) | 8.659 | 85.0 | 105.3 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 758.781 (735.430–782.132) | 11.466 (11.312–11.619) | 2.778 | 84.2 | 97.0 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 734.689 (730.065–739.313) | 30.199 (28.802–31.597) | 7.316 | 168.4 | 179.5 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 87.959 (87.271–88.647) | 1.173 (1.104–1.242) | 0.284 | 67.6 | 70.1 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 67.824 (66.846–68.802) | 1.229 (1.165–1.293) | 0.298 | 67.6 | 70.1 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 53.727 (51.436–56.018) | 5.301 (5.108–5.495) | 1.284 | 130.5 | 130.5 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 22.567 (22.367–22.767) | 0.323 (0.322–0.324) | 0.036 | 95.7 | 99.4 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 17.907 (16.782–19.032) | 0.345 (0.257–0.433) | 0.038 | 96.1 | 101.0 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 12.960 (12.945–12.976) | 0.267 (0.246–0.289) | 0.030 | 136.9 | 137.5 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 1,536.307 (1,528.553–1,544.061) | 39.389 (38.892–39.885) | 4.356 | 106.0 | 114.0 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 570.727 (559.429–582.024) | 16.771 (16.380–17.162) | 1.855 | 103.0 | 111.5 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 635.055 (624.400–645.710) | 28.118 (27.622–28.615) | 3.109 | 169.3 | 173.8 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 817.630 (815.370–819.890) | 2.940 (2.928–2.953) | 0.325 | 99.3 | 105.5 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 601.024 (598.348–603.701) | 2.396 (2.396–2.397) | 0.265 | 99.1 | 103.2 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 442.183 (394.893–489.472) | 16.330 (16.202–16.458) | 1.806 | 151.1 | 154.6 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 173.385 (169.168–177.601) | 1.489 (1.444–1.534) | 0.026 | 193.1 | 212.5 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 120.326 (119.136–121.517) | 0.969 (0.840–1.098) | 0.017 | 196.4 | 201.5 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 90.917 (89.852–91.982) | 0.833 (0.800–0.865) | 0.015 | 202.1 | 202.4 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 8,931.107 (8,793.484–9,068.729) | 351.475 (344.046–358.903) | 6.170 | 205.1 | 226.3 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 1,879.004 (1,854.540–1,903.468) | 96.475 (96.288–96.663) | 1.694 | 199.5 | 218.9 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 4,092.877 (3,836.469–4,349.284) | 103.716 (103.351–104.082) | 1.821 | 271.1 | 279.7 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 1,849.364 (1,798.471–1,900.257) | 23.906 (23.321–24.490) | 0.420 | 207.3 | 230.5 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 1,630.820 (1,594.285–1,667.354) | 23.525 (23.420–23.630) | 0.413 | 213.1 | 230.8 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 1,335.767 (1,308.424–1,363.111) | 44.303 (43.956–44.649) | 0.778 | 273.8 | 278.5 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 4,490.637 (4,418.355–4,562.919) | 11.054 (10.764–11.344) | 3.751 | 139.6 | 152.6 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 905.391 (898.854–911.929) | 1.635 (1.634–1.637) | 0.555 | 139.6 | 144.7 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 495.461 (448.728–542.193) | 1.488 (1.431–1.545) | 0.505 | 166.3 | 167.6 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 793.213 (781.215–805.211) | 17.234 (16.890–17.579) | 5.848 | 142.7 | 156.7 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 436.243 (416.733–455.752) | 11.947 (11.563–12.331) | 4.054 | 142.1 | 156.1 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 499.593 (498.099–501.087) | 12.207 (12.137–12.277) | 4.142 | 192.9 | 200.6 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 4,884.782 (4,786.090–4,983.473) | 10.840 (10.815–10.864) | 3.678 | 144.2 | 158.6 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 4,925.915 (4,339.814–5,512.015) | 13.261 (12.312–14.210) | 4.500 | 144.5 | 158.2 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 3,571.508 (3,118.326–4,024.690) | 44.409 (42.649–46.170) | 15.069 | 202.7 | 181.1 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 56,589.396 (52,569.066–60,609.726) | 49.761 (49.689–49.832) | 0.428 | 516.6 | 536.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 14,477.514 (14,274.785–14,680.244) | 16.511 (15.741–17.281) | 0.142 | 516.9 | 528.4 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 11,480.395 (10,899.960–12,060.829) | 9.918 (9.883–9.953) | 0.085 | 423.9 | 436.8 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 40,465.134 (37,429.881–43,500.387) | 12.944 (12.364–13.524) | 1.294 | 1578.2 | 1459.0 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 159.600 (158.599–160.601) | 3.820 (3.817–3.822) | 0.382 | 858.8 | 918.9 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 205.253 (203.105–207.402) | 3.106 (3.086–3.125) | 0.311 | 1291.6 | 1291.7 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 5.944 (5.920–5.968) | 19.217 (17.823–20.611) | 2.551 | 113.3 | 119.4 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 5.981 (5.948–6.013) | 7.743 (7.546–7.940) | 1.028 | 112.4 | 118.5 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 9.552 (8.965–10.139) | 5.573 (5.514–5.632) | 0.740 | 155.2 | 158.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 7.073 (7.065–7.081) | 17.133 (16.855–17.411) | 0.685 | 220.1 | 220.8 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 6.084 (5.993–6.175) | 15.559 (15.309–15.810) | 0.622 | 194.0 | 194.4 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 6.142 (5.815–6.468) | 13.148 (13.050–13.246) | 0.526 | 188.7 | 189.1 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 97.905 (96.024–99.786) | 0.128 (0.125–0.131) | 0.006 | 71.4 | 71.8 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 85.618 (82.706–88.529) | 0.119 (0.116–0.122) | 0.006 | 71.2 | 71.5 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 23.844 (23.796–23.892) | 0.070 (0.065–0.076) | 0.004 | 125.9 | 126.0 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 78.600 (77.486–79.715) | 0.971 (0.965–0.977) | 0.060 | 131.2 | 144.9 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 49.975 (49.499–50.452) | 0.604 (0.590–0.618) | 0.037 | 131.0 | 136.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 40.692 (40.112–41.273) | 0.716 (0.694–0.737) | 0.044 | 160.9 | 160.9 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 6.852 (6.850–6.855) | 0.044 (0.039–0.048) | 0.149 | 69.5 | 69.8 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 5.118 (5.076–5.159) | 0.033 (0.032–0.034) | 0.113 | 69.3 | 69.6 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 1.428 (1.370–1.486) | 0.065 (0.054–0.076) | 0.222 | 126.0 | 126.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 6.735 (6.662–6.807) | 6.613 (6.588–6.637) | 1.470 | 68.7 | 73.9 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 4.453 (4.397–4.509) | 3.969 (3.955–3.984) | 0.882 | 68.8 | 74.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 15.490 (15.251–15.729) | 4.618 (4.484–4.753) | 1.026 | 132.2 | 134.7 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.070 (0.062–0.079) | 0.005 (0.004–0.006) | 0.024 | 62.5 | 62.7 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.041 (0.030–0.052) | 0.011 (0.005–0.016) | 0.055 | 63.1 | 63.3 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.555 (0.533–0.576) | 0.089 (0.065–0.114) | 0.466 | 118.6 | 118.7 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.095 (0.092–0.098) | 0.010 (0.004–0.016) | 0.054 | 62.9 | 63.1 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.070 (0.044–0.097) | 0.009 (0.004–0.014) | 0.049 | 63.1 | 63.3 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.714 (0.708–0.719) | 0.090 (0.064–0.116) | 0.468 | 119.4 | 119.5 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.102 (0.089–0.115) | 0.007 (0.003–0.011) | 0.055 | 62.5 | 62.8 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.055 (0.039–0.071) | 0.006 (0.003–0.009) | 0.048 | 62.9 | 63.1 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.648 (0.486–0.810) | 0.067 (0.055–0.079) | 0.523 | 118.9 | 119.0 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.128 (0.105–0.151) | 0.015 (0.007–0.024) | 0.120 | 63.1 | 63.3 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.040 (0.032–0.048) | 0.009 (0.004–0.015) | 0.072 | 63.7 | 63.9 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.474 (0.377–0.570) | 0.067 (0.049–0.086) | 0.527 | 118.9 | 119.0 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.128 (0.114–0.142) | 0.007 (0.004–0.009) | 0.052 | 63.1 | 63.3 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.045 (0.034–0.057) | 0.009 (0.004–0.014) | 0.068 | 62.7 | 62.8 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.627 (0.521–0.733) | 0.143 (0.075–0.211) | 1.118 | 119.1 | 119.2 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 1.079 (1.026–1.131) | 4.628 (4.585–4.671) | 3.178 | 62.9 | 63.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 1.037 (0.973–1.100) | 4.137 (4.096–4.178) | 2.841 | 63.0 | 63.2 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 63.407 (58.543–68.271) | 8.553 (8.174–8.932) | 5.874 | 128.8 | 129.0 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 1.635 (1.555–1.716) | 13.205 (12.449–13.961) | 9.208 | 62.9 | 63.2 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 1.284 (1.281–1.287) | 6.393 (5.936–6.849) | 4.458 | 62.9 | 63.1 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 97.254 (84.122–110.386) | 43.220 (11.741–74.699) | 30.139 | 128.4 | 128.6 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 2.026 (1.770–2.283) | 6.775 (6.321–7.229) | 4.698 | 63.0 | 63.2 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 2.125 (2.037–2.213) | 10.262 (10.154–10.370) | 7.117 | 63.1 | 63.3 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 133.551 (127.223–139.878) | 8.856 (8.529–9.183) | 6.141 | 127.9 | 128.1 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 1.705 (1.652–1.757) | 36.650 (36.113–37.187) | 3.733 | 69.0 | 69.9 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 1.569 (1.452–1.686) | 36.456 (36.089–36.824) | 3.713 | 68.9 | 69.8 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 57.111 (56.116–58.106) | 28.177 (27.468–28.885) | 2.870 | 133.8 | 135.9 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 1.221 (1.194–1.248) | 30.642 (30.178–31.106) | 3.121 | 68.4 | 69.4 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 1.598 (1.566–1.631) | 32.471 (32.455–32.488) | 3.307 | 69.1 | 69.4 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 55.286 (53.921–56.652) | 27.062 (25.256–28.868) | 2.756 | 133.9 | 135.4 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 1.445 (1.435–1.456) | 34.549 (33.478–35.621) | 3.519 | 68.5 | 69.5 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 1.283 (1.198–1.369) | 33.458 (32.615–34.301) | 3.407 | 68.7 | 69.7 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 63.086 (61.121–65.051) | 33.058 (31.851–34.265) | 3.367 | 133.8 | 135.5 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 3.386 (3.243–3.530) | 0.019 (0.017–0.022) | 0.691 | 64.8 | 66.5 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 3.004 (2.964–3.044) | 0.014 (0.004–0.025) | 0.516 | 65.3 | 65.5 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 4.148 (4.115–4.181) | 0.087 (0.081–0.094) | 3.118 | 120.6 | 120.8 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 3.383 (3.362–3.404) | 0.010 (0.004–0.017) | 0.371 | 65.4 | 66.8 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 3.631 (3.400–3.863) | 0.019 (0.007–0.031) | 0.665 | 65.6 | 66.0 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 3.880 (3.787–3.974) | 0.092 (0.069–0.115) | 3.278 | 120.3 | 120.7 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 3.222 (3.106–3.338) | 0.007 (0.004–0.009) | 0.242 | 64.9 | 66.5 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 2.522 (2.474–2.570) | 0.009 (0.004–0.015) | 0.348 | 65.4 | 65.6 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 2.947 (2.937–2.957) | 0.089 (0.066–0.113) | 3.298 | 120.1 | 120.1 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 2.294 (2.233–2.356) | 0.008 (0.003–0.013) | 0.306 | 64.6 | 64.9 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 2.257 (2.198–2.315) | 0.008 (0.003–0.013) | 0.299 | 65.1 | 65.3 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 2.985 (2.952–3.017) | 0.098 (0.068–0.128) | 3.637 | 119.7 | 119.7 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 2.920 (2.888–2.952) | 0.006 (0.003–0.008) | 0.204 | 64.7 | 65.0 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 2.908 (2.785–3.030) | 0.004 (0.003–0.005) | 0.147 | 65.8 | 66.5 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 3.011 (2.805–3.217) | 0.162 (0.080–0.245) | 6.012 | 119.9 | 119.9 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 249.418 (246.688–252.148) | 61.375 (60.882–61.868) | 1.385 | shared 65.9 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 185.548 (183.989–187.106) | 44.963 (44.444–45.482) | 1.015 | shared 65.9 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 5,495.086 (5,390.114–5,600.058) | 2,371.801 (2,318.883–2,424.719) | 53.525 | shared 111.0 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 206.548 (202.999–210.097) | 47.039 (46.171–47.906) | 1.062 | shared 64.5 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 173.926 (173.498–174.354) | 39.389 (39.260–39.519) | 0.889 | shared 64.3 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 5,411.353 (5,356.830–5,465.876) | 2,356.813 (2,331.048–2,382.578) | 53.187 | shared 108.9 | — |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 8.218 (8.171–8.265) | 0.282 (0.279–0.285) | 0.157 | 65.0 | 65.3 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 4.167 (3.948–4.386) | 0.144 (0.143–0.144) | 0.080 | 65.4 | 65.6 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 2.925 (2.872–2.977) | 0.141 (0.122–0.160) | 0.079 | 129.3 | 129.4 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 5.938 (5.725–6.152) | 0.311 (0.300–0.321) | 0.173 | 65.0 | 66.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 2.476 (2.451–2.502) | 0.141 (0.141–0.141) | 0.078 | 65.1 | 65.3 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 2.211 (1.965–2.457) | 0.124 (0.118–0.130) | 0.069 | 128.9 | 129.1 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 8.750 (8.674–8.825) | 0.351 (0.334–0.367) | 0.195 | 65.1 | 65.3 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 4.443 (4.429–4.456) | 0.188 (0.184–0.193) | 0.105 | 65.0 | 66.2 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 3.108 (3.026–3.189) | 0.171 (0.171–0.171) | 0.095 | 129.1 | 129.2 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 9,882.053 (8,197.526–11,566.580) | 60.290 (57.485–63.095) | 6.029 | 842.1 | 902.7 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 1,538.120 (1,513.510–1,562.729) | 12.309 (12.270–12.348) | 1.231 | 842.7 | 903.7 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 1,018.101 (1,003.744–1,032.458) | 4.239 (4.232–4.247) | 0.424 | 911.9 | 912.4 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 178.292 (172.577–184.007) | 0.856 (0.851–0.860) | 0.086 | 95.2 | 98.5 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 85.238 (82.989–87.487) | 0.462 (0.449–0.476) | 0.046 | 95.8 | 98.8 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 64.339 (63.253–65.425) | 0.376 (0.346–0.407) | 0.038 | 160.0 | 160.4 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 1,921.789 (1,920.559–1,923.019) | 2.116 (2.098–2.134) | 0.212 | 381.6 | 398.1 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 14.152 (13.399–14.905) | 0.960 (0.881–1.038) | 0.096 | 230.7 | 245.7 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 29.080 (27.283–30.878) | 0.860 (0.840–0.881) | 0.086 | 366.3 | 366.4 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 18.820 (18.800–18.841) | 0.156 (0.155–0.157) | 0.391 | 70.5 | 70.8 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 0.663 (0.636–0.691) | 0.087 (0.081–0.094) | 0.219 | 66.9 | 67.2 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 1.514 (1.413–1.615) | 0.113 (0.095–0.131) | 0.283 | 125.6 | 125.6 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 22.892 (22.255–23.529) | 0.185 (0.183–0.186) | 0.462 | 70.7 | 71.5 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 0.639 (0.625–0.652) | 0.087 (0.083–0.091) | 0.217 | 67.0 | 67.2 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 1.587 (1.415–1.759) | 0.101 (0.088–0.114) | 0.253 | 125.1 | 125.2 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 23.687 (21.924–25.449) | 0.185 (0.165–0.204) | 0.462 | 71.1 | 75.4 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 0.695 (0.614–0.776) | 0.082 (0.077–0.087) | 0.205 | 67.0 | 67.3 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 1.629 (1.548–1.711) | 0.098 (0.089–0.106) | 0.245 | 125.2 | 125.3 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 19.218 (19.000–19.435) | 0.151 (0.146–0.157) | 0.378 | 70.3 | 70.6 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 0.657 (0.625–0.688) | 0.085 (0.079–0.092) | 0.213 | 66.7 | 67.0 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.434 (1.397–1.471) | 0.128 (0.097–0.159) | 0.319 | 124.8 | 124.9 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 18.534 (18.406–18.662) | 0.157 (0.150–0.164) | 0.393 | 70.5 | 70.9 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.773 (0.722–0.824) | 0.094 (0.093–0.094) | 0.234 | 66.9 | 67.2 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 1.800 (1.760–1.839) | 0.120 (0.107–0.133) | 0.299 | 126.0 | 126.1 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 4,298.643 (2,886.551–5,710.735) | 23.265 (22.796–23.734) | 5.657 | 132.2 | 118.0 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 807.800 (805.175–810.426) | 7.614 (7.316–7.912) | 1.851 | 131.8 | 138.0 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 672.982 (668.105–677.860) | 6.397 (6.316–6.478) | 1.555 | 182.8 | 184.0 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 2,435.170 (2,434.934–2,435.407) | 22.488 (22.077–22.900) | 0.463 | 528.5 | 531.6 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 42.880 (39.586–46.174) | 13.545 (13.482–13.608) | 0.279 | 321.8 | 329.0 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 65.813 (64.562–67.065) | 9.383 (8.963–9.803) | 0.193 | 524.3 | 527.3 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 9.284 (9.183–9.384) | 106.424 (105.723–107.125) | 354.746 | 91.1 | 148.1 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 8.893 (8.712–9.073) | 94.659 (93.596–95.721) | 315.530 | 92.3 | 148.7 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 7.208 (7.114–7.302) | 102.827 (97.736–107.917) | 342.755 | 128.8 | 183.7 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 219.183 (193.959–244.407) | 1.947 (1.712–2.182) | 0.032 | 194.9 | 216.0 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 146.314 (145.220–147.408) | 1.307 (1.293–1.322) | 0.021 | 195.0 | 206.3 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 152.130 (150.941–153.318) | 2.055 (1.307–2.802) | 0.033 | 205.5 | 209.6 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 2,836.112 (2,605.277–3,066.948) | 6.741 (6.569–6.912) | 0.057 | 370.2 | 403.8 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 2,030.193 (1,874.046–2,186.339) | 6.281 (6.201–6.360) | 0.053 | 370.4 | 376.5 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 1,057.448 (1,019.804–1,095.092) | 3.140 (3.132–3.148) | 0.027 | 295.5 | 299.0 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 514.432 (477.804–551.061) | 7.999 (7.597–8.401) | 0.067 | 552.0 | 605.5 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 290.870 (284.697–297.043) | 4.331 (4.206–4.455) | 0.036 | 552.4 | 557.8 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 189.470 (186.754–192.185) | 3.484 (3.335–3.633) | 0.029 | 397.0 | 400.3 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 350.691 (342.541–358.842) | 7.895 (7.727–8.063) | 0.197 | 597.8 | 662.9 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 133.569 (128.227–138.911) | 3.969 (3.543–4.396) | 0.099 | 621.0 | 625.9 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 78.761 (77.570–79.952) | 2.315 (2.297–2.333) | 0.058 | 434.5 | 437.2 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 31.637 (31.390–31.884) | 0.266 (0.265–0.267) | 0.027 | 108.3 | 111.7 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 26.580 (26.369–26.791) | 0.198 (0.194–0.203) | 0.020 | 109.8 | 117.3 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 27.303 (27.125–27.481) | 0.298 (0.281–0.316) | 0.031 | 145.6 | 146.2 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 1,691.984 (1,660.500–1,723.467) | 1.147 (1.065–1.228) | 0.024 | 328.4 | 338.1 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 75.144 (74.129–76.159) | 1.123 (1.043–1.203) | 0.024 | 283.5 | 295.4 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 1,024.881 (1,011.043–1,038.719) | 0.452 (0.394–0.510) | 0.010 | 321.1 | 321.2 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 2.716 (2.657–2.774) | 0.764 (0.607–0.920) | 0.007 | 80.4 | 86.4 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 2.754 (2.740–2.768) | 0.567 (0.516–0.618) | 0.005 | 80.0 | 85.5 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 5.680 (5.607–5.753) | 0.590 (0.583–0.598) | 0.005 | 134.8 | 135.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 165.803 (153.430–178.175) | 4.223 (4.174–4.271) | 0.138 | 148.4 | 148.8 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 3.994 (3.882–4.106) | 1.459 (1.446–1.472) | 0.048 | 115.6 | 115.8 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 7.514 (7.042–7.986) | 2.963 (2.815–3.110) | 0.097 | 172.0 | 178.7 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 26,471.131 (24,184.102–28,758.159) | 6.331 (6.299–6.363) | 0.009 | 435.3 | 422.0 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 29.933 (29.379–30.487) | 6.267 (6.157–6.376) | 0.009 | 330.7 | 342.1 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 28,919.191 (28,580.846–29,257.537) | 2.317 (2.304–2.329) | 0.003 | 406.2 | 383.4 |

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
