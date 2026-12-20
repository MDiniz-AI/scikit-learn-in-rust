# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `bf95fd5ee4d76bdcd886e33f48d98c1356fe587f` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

Workers disabled bytecode writes and verified checked-hash caches for both Rust wrappers.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 50 / 0 / 21 | 57 / 0 / 14 |
| All (71) | Fit | 44 / 0 / 27 | 54 / 0 / 17 |
| All (71) | Peak worker RSS | 65 / 0 / 6 | 35 / 2 / 34 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 50 / 0 / 20 | 56 / 0 / 14 |
| Without Taxi (70) | Fit | 43 / 0 / 27 | 53 / 0 / 17 |
| Without Taxi (70) | Peak worker RSS | 64 / 0 / 6 | 34 / 2 / 34 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 29 / 29 | 70 / 45 / 29 |
| Without Taxi | 70 | 57 / 29 / 29 | 69 / 44 / 28 |
| ExtraTreesClassifier | 6 | 2 / 1 / 1 | 6 / 6 / 3 |
| ExtraTreesRegressor | 3 | 2 / 1 / 1 | 3 / 1 / 1 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 1 / 0 |
| HistGradientBoostingClassifier | 4 | 4 / 1 / 1 | 4 / 2 / 1 |
| HistGradientBoostingRegressor | 3 | 3 / 2 / 2 | 3 / 3 / 1 |
| IsolationForest | 6 | 3 / 3 / 3 | 6 / 1 / 0 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 1 |
| LogisticRegression | 16 | 11 / 5 / 5 | 16 / 10 / 9 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 1 |
| Ridge | 15 | 15 / 10 / 10 | 14 / 6 / 4 |
| RidgeClassifier | 8 | 8 / 4 / 4 | 8 / 8 / 8 |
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
| Response (ms) | fraud · ExtraTreesClassifier (32 trees) | 185.261 | 110.717 | 74.544 |
| Response (ms) | mnist · KMeans pixels | 9.726 | 2.834 | 6.892 |
| Response (ms) | cover · LogisticRegression | 18.229 | 11.980 | 6.248 |
| Response (ms) | taxi · Ridge | 3.834 | 1.224 | 2.610 |
| Response (ms) | news · MultinomialNB | 7.808 | 5.472 | 2.336 |
| Fit (ms) | fraud · HistGradientBoostingClassifier | 1,884.360 | 1,054.415 | 829.945 |
| Fit (ms) | bank · ExtraTreesClassifier (32 trees) | 2,279.576 | 1,492.329 | 787.247 |
| Fit (ms) | har · LogisticRegression | 916.934 | 422.848 | 494.086 |
| Fit (ms) | har · HistGradientBoostingClassifier | 3,914.338 | 3,456.918 | 457.420 |
| Fit (ms) | mnist · KMeans pixels | 1,084.780 | 649.579 | 435.201 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 631.797 | 432.656 | 199.141 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 557.953 | 398.500 | 159.453 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 528.453 | 436.594 | 91.859 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 375.797 | 297.078 | 78.719 |
| Peak worker RSS (MiB) | imdb · MultinomialNB | 194.453 | 189.328 | 5.125 |

### Which joint wins repeated?

Each screen compares its own candidate with the named reference. Both means the same dataset, model and variant met all four conditions in both screens. Timing variation can change membership.

| Reference | Prior | Current | Both | Prior only | Current only |
|---|---:|---:|---:|---:|---:|
| scikit-learn | 28 | 29 | 25 | 3 | 4 |
| Old Rust | 38 | 29 | 25 | 13 | 4 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.586 / 0.418 / 1.944 | 0.020 / 0.021 / 0.083 | 63.8 / 63.5 / 119.1 | 1.40× / 0.93× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 7.670 / 2.931 / 21.823 | 0.409 / 0.168 / 1.646 | 64.2 / 64.9 / 128.0 | 2.62× / 2.44× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 6.470 / 5.300 / 16.069 | 0.063 / 0.073 / 0.421 | 62.9 / 63.8 / 127.1 | 1.22× / 0.87× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.035 / 0.041 / 0.713 | 0.008 / 0.009 / 0.109 | 63.1 / 63.2 / 119.3 | 0.86× / 0.90× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 29.372 / 30.058 / 47.652 | 1.300 / 0.425 / 2.337 | 67.5 / 67.0 / 130.9 | 0.98× / 3.06× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 5.082 / 3.894 / 18.450 | 0.435 / 0.220 / 0.608 | 63.5 / 63.6 / 127.9 | 1.30× / 1.98× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.505 / 0.442 / 1.292 | 0.025 / 0.024 / 0.114 | 65.4 / 64.8 / 120.2 | 1.14× / 1.04× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 7.116 / 8.882 / 7.310 | 0.197 / 0.168 / 0.356 | 83.6 / 83.8 / 136.8 | 0.80× / 1.17× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 376.697 / 322.655 / 291.771 | 33.010 / 8.187 / 8.659 | 94.2 / 92.6 / 167.1 | 1.17× / 4.03× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 74.986 / 66.469 / 44.093 | 0.749 / 0.543 / 2.972 | 66.6 / 66.4 / 128.4 | 1.13× / 1.38× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 1.200 / 1.354 / 1.781 | 0.050 / 0.053 / 0.190 | 67.0 / 68.7 / 124.0 | 0.89× / 0.95× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 902.957 / 976.638 / 1,090.782 | 38.191 / 17.714 / 46.289 | 96.5 / 96.6 / 178.6 | 0.92× / 2.16× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 124.208 / 69.243 / 70.648 | 1.698 / 1.675 / 6.923 | 69.6 / 70.4 / 130.0 | 1.79× / 1.01× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 25.668 / 40.477 / 20.158 | 0.612 / 1.404 / 0.392 | 100.6 / 101.2 / 139.4 | 0.63× / 0.44× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 3,661.049 / 2,279.576 / 1,492.329 | 81.686 / 30.638 / 53.665 | 103.3 / 103.7 / 172.8 | 1.61× / 2.67× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 1,316.438 / 865.910 / 733.816 | 3.434 / 3.081 / 59.842 | 104.9 / 105.0 / 152.7 | 1.52× / 1.11× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 292.454 / 201.634 / 187.119 | 2.621 / 1.278 / 1.915 | 214.0 / 204.6 / 205.5 | 1.45× / 2.05× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 12,368.967 / 2,513.131 / 5,524.005 | 306.018 / 185.261 / 110.717 | 233.0 / 225.0 / 276.1 | 4.92× / 1.65× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 2,030.019 / 1,884.360 / 1,054.415 | 26.277 / 27.387 / 37.154 | 234.8 / 236.6 / 280.6 | 1.08× / 0.96× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 4,553.314 / 916.934 / 422.848 | 12.841 / 1.858 / 1.276 | 152.8 / 144.5 / 168.2 | 4.97× / 6.91× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 765.568 / 479.592 / 582.492 | 16.817 / 14.826 / 14.689 | 157.0 / 156.5 / 192.9 | 1.60× / 1.13× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 4,885.476 / 3,914.338 / 3,456.918 | 9.747 / 8.943 / 29.617 | 158.4 / 158.4 / 215.8 | 1.25× / 1.09× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 52,840.543 / 15,837.683 / 17,196.596 | 49.751 / 18.229 / 11.980 | 555.8 / 528.5 / 436.6 | 3.34× / 2.73× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 35,315.836 / 239.190 / 264.016 | 11.059 / 5.964 / 3.943 | 1637.7 / 919.9 / 1295.4 | 147.65× / 1.85× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 5.550 / 5.929 / 9.364 | 20.152 / 7.808 / 5.472 | 118.7 / 118.9 / 158.7 | 0.94× / 2.58× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 6.429 / 5.670 / 4.494 | 16.199 / 13.617 / 11.515 | 220.6 / 194.5 / 189.3 | 1.13× / 1.19× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 75.638 / 75.749 / 25.821 | 0.109 / 0.103 / 0.098 | 71.3 / 71.7 / 128.5 | 1.00× / 1.06× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 97.642 / 52.214 / 30.557 | 1.462 / 0.821 / 0.473 | 144.9 / 135.8 / 160.3 | 1.87× / 1.78× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 5.118 / 4.546 / 1.167 | 0.032 / 0.030 / 0.049 | 69.8 / 69.8 / 125.5 | 1.13× / 1.07× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 6.127 / 4.001 / 13.847 | 5.953 / 3.474 / 3.926 | 74.1 / 74.3 / 134.5 | 1.53× / 1.71× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.056 / 0.025 / 0.259 | 0.004 / 0.004 / 0.043 | 62.6 / 63.0 / 118.9 | 2.24× / 0.85× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 0.604 / 0.620 / 24.027 | 2.420 / 0.602 / 3.659 | 62.7 / 62.8 / 128.3 | 0.95× / 3.93× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 0.850 / 1.076 / 28.361 | 19.026 / 5.690 / 17.110 | 69.9 / 69.5 / 136.8 | 0.95× / 4.02× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 1.836 / 1.826 / 1.828 | 0.005 / 0.005 / 0.064 | 65.0 / 66.3 / 119.5 | 1.02× / 0.88× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 173.368 / 167.187 / 5,478.633 | 42.808 / 41.629 / 2,380.860 | 66.0 / 66.0 / 110.9 | 1.04× / 1.03× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 165.608 / 173.379 / 4,248.625 | 38.469 / 40.038 / 1,853.845 | 64.3 / 64.7 / 108.8 | 0.96× / 0.96× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 6.974 / 3.149 / 2.312 | 0.277 / 0.135 / 0.139 | 66.2 / 65.4 / 129.2 | 2.21× / 2.05× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 7,385.918 / 1,084.780 / 649.579 | 37.002 / 9.726 / 2.834 | 884.2 / 901.9 / 911.4 | 6.81× / 3.80× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 143.973 / 75.410 / 58.711 | 0.683 / 0.396 / 0.299 | 98.3 / 98.3 / 160.3 | 1.91× / 1.72× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 1,591.994 / 13.924 / 24.939 | 1.946 / 0.795 / 0.684 | 396.5 / 245.8 / 366.5 | 114.34× / 2.45× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 19.786 / 0.611 / 1.533 | 0.162 / 0.079 / 0.108 | 72.3 / 68.8 / 125.6 | 30.75× / 2.01× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 2,296.174 / 425.680 / 303.407 | 9.410 / 4.126 / 3.902 | 135.1 / 134.5 / 180.5 | 5.39× / 2.28× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 1,800.639 / 22.037 / 39.982 | 16.797 / 7.224 / 5.061 | 531.7 / 321.3 / 522.5 | 81.71× / 2.33× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 6.027 / 5.746 / 5.182 | 71.852 / 70.675 / 76.356 | 148.0 / 148.1 / 182.6 | 1.05× / 1.02× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 102.694 / 79.930 / 79.763 | 1.026 / 0.684 / 0.730 | 207.2 / 200.1 / 195.9 | 1.28× / 1.50× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 1,303.488 / 1,001.294 / 655.352 | 2.181 / 1.479 / 1.200 | 403.2 / 375.8 / 297.1 | 1.30× / 1.47× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 260.162 / 192.869 / 99.029 | 3.391 / 2.375 / 1.871 | 605.6 / 558.0 / 398.5 | 1.35× / 1.43× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 210.638 / 128.753 / 64.635 | 8.056 / 3.486 / 1.668 | 682.7 / 631.8 / 432.7 | 1.64× / 2.31× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 21.146 / 16.171 / 11.426 | 0.174 / 0.115 / 0.141 | 110.5 / 110.8 / 142.8 | 1.31× / 1.52× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 950.982 / 34.980 / 619.646 | 0.622 / 0.593 / 0.254 | 337.7 / 293.6 / 320.7 | 27.19× / 1.05× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 1.529 / 1.587 / 3.336 | 0.398 / 0.341 / 0.343 | 84.9 / 85.0 / 134.7 | 0.96× / 1.17× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 90.968 / 2.539 / 3.767 | 2.504 / 0.904 / 1.099 | 147.7 / 114.9 / 177.2 | 35.83× / 2.77× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 22,615.572 / 19.296 / 19,879.681 | 6.788 / 3.834 / 1.224 | 434.5 / 341.6 / 406.0 | 1172.04× / 1.77× |

## Memory above the start of each phase

MiB, **old Rust / new Rust / Python**. Peak is the largest sampled worker RSS. Increase is the median of each round’s peak minus its own starting RSS. Query starts after fitting, so retained memory can reduce the apparent increase. Short peaks can escape sampling. Online updates and predictions share one replay and have no separate phase measurements.

| Case | Fit peak | Fit increase | Query peak | Query increase |
|---|---:|---:|---:|---:|
| cancer · LogisticRegression | 63.45 / 63.06 / 119.06 | 0.72 / 0.86 / 0.48 | 63.80 / 63.45 / 119.09 | 0.27 / 0.33 / 0.03 |
| cancer · ExtraTreesClassifier (32 trees) | 63.81 / 64.59 / 127.94 | 1.53 / 1.55 / 0.95 | 64.20 / 64.91 / 128.00 | 0.20 / 0.11 / 0.03 |
| cancer · HistGradientBoostingClassifier | 62.58 / 63.45 / 127.14 | 1.06 / 1.11 / 1.00 | 62.86 / 63.75 / 127.14 | 0.11 / 0.14 / 0.03 |
| concrete · Ridge | 62.83 / 62.91 / 119.23 | 0.55 / 0.50 / 0.19 | 63.11 / 63.22 / 119.31 | 0.17 / 0.22 / 0.03 |
| concrete · ExtraTreesRegressor (32 trees) | 65.69 / 65.62 / 130.55 | 3.58 / 3.11 / 4.00 | 67.52 / 67.00 / 130.94 | 0.19 / 0.12 / 0.03 |
| concrete · HistGradientBoostingRegressor | 63.28 / 63.36 / 127.86 | 0.91 / 0.97 / 0.98 | 63.50 / 63.59 / 127.88 | 0.08 / 0.08 / 0.03 |
| bike · Ridge | 64.31 / 64.50 / 119.56 | 1.94 / 1.94 / 0.95 | 65.44 / 64.80 / 120.16 | 0.16 / 0.20 / 0.09 |
| bike · Ridge calendar | 81.38 / 81.95 / 136.62 | 9.30 / 9.88 / 8.19 | 83.59 / 83.77 / 136.75 | 1.81 / 1.58 / 0.09 |
| bike · ExtraTreesRegressor (32 trees) | 81.52 / 80.06 / 158.09 | 18.62 / 17.50 / 30.11 | 94.22 / 92.62 / 167.11 | 0.20 / 0.20 / 0.12 |
| bike · HistGradientBoostingRegressor | 64.83 / 64.89 / 127.91 | 1.89 / 1.84 / 1.05 | 66.61 / 66.39 / 128.41 | 0.19 / 0.19 / 0.06 |
| housing · Ridge | 66.41 / 66.72 / 122.45 | 2.86 / 2.91 / 1.86 | 66.97 / 68.66 / 124.00 | 0.45 / 0.20 / 0.03 |
| housing · ExtraTreesRegressor (32 trees) | 85.19 / 83.70 / 167.48 | 21.19 / 19.78 / 39.06 | 96.45 / 96.58 / 178.62 | 0.23 / 0.64 / 0.03 |
| housing · HistGradientBoostingRegressor | 67.28 / 67.64 / 129.44 | 3.31 / 3.86 / 2.03 | 69.56 / 70.36 / 129.98 | 0.14 / 0.14 / 0.03 |
| bank · LogisticRegression | 96.30 / 96.25 / 139.06 | 16.52 / 16.83 / 2.47 | 100.56 / 101.19 / 139.39 | 3.64 / 3.69 / 0.03 |
| bank · ExtraTreesClassifier (32 trees) | 103.34 / 103.67 / 169.56 | 23.50 / 23.97 / 25.30 | 99.58 / 100.58 / 172.83 | 7.09 / 7.14 / 0.03 |
| bank · HistGradientBoostingClassifier | 99.27 / 99.33 / 151.92 | 19.52 / 19.59 / 7.33 | 104.94 / 105.00 / 152.67 | 3.59 / 3.62 / 0.03 |
| fraud · LogisticRegression | 193.03 / 196.33 / 202.20 | 62.81 / 65.95 / 15.36 | 214.02 / 204.64 / 205.55 | 13.23 / 4.30 / 0.91 |
| fraud · ExtraTreesClassifier (32 trees) | 206.34 / 206.88 / 265.64 | 75.62 / 75.91 / 70.22 | 232.97 / 224.95 / 276.06 | 13.25 / 13.28 / 6.64 |
| fraud · HistGradientBoostingClassifier | 209.33 / 208.06 / 271.11 | 78.80 / 77.48 / 76.11 | 234.75 / 236.59 / 280.64 | 13.22 / 13.25 / 0.03 |
| har · LogisticRegression | 139.47 / 139.45 / 166.89 | 33.41 / 33.38 / 4.09 | 152.80 / 144.48 / 168.17 | 13.00 / 4.95 / 0.08 |
| har · ExtraTreesClassifier (32 trees) | 142.94 / 142.16 / 192.86 | 36.42 / 36.16 / 22.05 | 156.95 / 156.45 / 177.53 | 12.84 / 12.84 / 6.72 |
| har · HistGradientBoostingClassifier | 144.64 / 145.30 / 210.45 | 38.27 / 38.69 / 39.45 | 158.42 / 158.39 / 215.78 | 12.84 / 12.86 / 0.08 |
| cover · LogisticRegression | 518.00 / 517.30 / 423.41 | 209.45 / 208.69 / 57.97 | 555.78 / 528.45 / 436.59 | 102.36 / 11.06 / 13.17 |
| fashion · RidgeClassifier | 1578.17 / 858.88 / 1293.19 | 1097.09 / 377.42 / 755.75 | 1637.70 / 919.88 / 1295.38 | 60.06 / 60.31 / 0.05 |
| news · MultinomialNB | 112.33 / 112.83 / 155.70 | 31.44 / 31.53 / 27.91 | 118.69 / 118.89 / 158.73 | 6.30 / 6.00 / 3.03 |
| imdb · MultinomialNB | 219.92 / 194.08 / 188.16 | 81.08 / 55.08 / 3.05 | 220.62 / 194.45 / 189.33 | 0.64 / 0.30 / 0.47 |
| movies · Ridge | 71.14 / 71.47 / 127.19 | 6.45 / 6.53 / 6.20 | 71.33 / 71.67 / 128.53 | 0.11 / 0.12 / 0.03 |
| adult · LogisticRegression | 131.25 / 131.48 / 160.30 | 28.81 / 29.52 / 1.16 | 144.92 / 135.78 / 160.33 | 13.61 / 4.23 / 0.03 |
| ames · Ridge | 69.53 / 69.50 / 125.48 | 4.66 / 4.62 / 4.47 | 69.78 / 69.78 / 125.55 | 0.16 / 0.20 / 0.03 |
| ecg · ExtraTreesClassifier (32 trees) | 68.94 / 69.00 / 131.98 | 2.12 / 2.09 / 1.02 | 74.11 / 74.31 / 134.47 | 5.00 / 5.22 / 2.45 |
| energy · Ridge fold1 | 62.16 / 62.78 / 118.62 | 0.72 / 0.70 / 0.17 | 62.38 / 62.98 / 118.69 | 0.12 / 0.11 / 0.03 |
| energy · Ridge fold2 | 62.03 / 62.44 / 118.45 | 0.75 / 0.83 / 0.20 | 62.25 / 62.64 / 118.52 | 0.14 / 0.12 / 0.03 |
| energy · Ridge fold3 | 62.34 / 62.17 / 118.47 | 0.70 / 0.84 / 0.17 | 62.56 / 62.38 / 118.53 | 0.12 / 0.11 / 0.03 |
| energy · Ridge fold4 | 62.09 / 62.30 / 118.83 | 0.72 / 0.88 / 0.16 | 62.30 / 62.50 / 118.89 | 0.12 / 0.12 / 0.03 |
| energy · Ridge fold5 | 62.12 / 62.17 / 118.34 | 0.72 / 0.78 / 0.17 | 62.33 / 62.36 / 118.41 | 0.12 / 0.11 / 0.03 |
| thyroid · IsolationForest (64 trees) seed42 | 62.50 / 62.55 / 128.11 | 1.00 / 0.98 / 1.56 | 62.72 / 62.78 / 128.28 | 0.16 / 0.17 / 0.11 |
| thyroid · IsolationForest (64 trees) seed43 | 62.38 / 62.31 / 127.92 | 0.94 / 1.00 / 1.56 | 62.58 / 62.56 / 128.08 | 0.14 / 0.19 / 0.11 |
| thyroid · IsolationForest (64 trees) seed44 | 62.45 / 62.50 / 128.02 | 1.06 / 1.00 / 1.56 | 62.66 / 62.75 / 128.20 | 0.14 / 0.19 / 0.14 |
| shuttle · IsolationForest (64 trees) seed42 | 68.33 / 68.41 / 133.03 | 3.48 / 3.47 / 3.97 | 69.30 / 69.41 / 133.16 | 0.91 / 0.94 / 0.06 |
| shuttle · IsolationForest (64 trees) seed43 | 68.97 / 68.53 / 132.78 | 3.47 / 3.55 / 3.77 | 69.94 / 69.53 / 133.62 | 0.91 / 0.94 / 0.05 |
| shuttle · IsolationForest (64 trees) seed44 | 68.31 / 68.11 / 134.62 | 3.47 / 3.47 / 4.77 | 69.30 / 69.11 / 136.75 | 0.91 / 0.94 / 0.06 |
| veterans · LogisticRegression fold1 | 64.52 / 64.84 / 119.12 | 2.25 / 2.58 / 0.42 | 64.72 / 66.30 / 119.19 | 0.14 / 0.16 / 0.05 |
| veterans · LogisticRegression fold2 | 64.44 / 64.78 / 119.33 | 2.20 / 2.41 / 0.44 | 64.66 / 65.02 / 119.38 | 0.14 / 0.14 / 0.05 |
| veterans · LogisticRegression fold3 | 64.53 / 64.91 / 119.22 | 2.22 / 2.44 / 0.44 | 64.75 / 65.11 / 119.25 | 0.14 / 0.14 / 0.03 |
| veterans · LogisticRegression fold4 | 64.61 / 64.78 / 119.50 | 2.14 / 2.47 / 0.42 | 64.84 / 65.00 / 119.53 | 0.14 / 0.14 / 0.03 |
| veterans · LogisticRegression fold5 | 64.83 / 64.78 / 119.05 | 2.25 / 2.41 / 0.42 | 65.05 / 65.02 / 119.11 | 0.16 / 0.14 / 0.03 |
| digits · KMeans seed42 | 65.02 / 65.11 / 128.94 | 1.72 / 1.73 / 1.30 | 65.28 / 65.38 / 129.00 | 0.19 / 0.17 / 0.03 |
| digits · KMeans seed43 | 65.14 / 64.97 / 129.14 | 1.73 / 1.72 / 1.27 | 66.19 / 65.22 / 129.22 | 0.20 / 0.16 / 0.03 |
| digits · KMeans seed44 | 65.02 / 65.09 / 128.94 | 1.69 / 1.75 / 1.31 | 65.28 / 65.36 / 129.00 | 0.19 / 0.19 / 0.03 |
| mnist · KMeans pixels | 842.08 / 841.75 / 909.33 | 360.84 / 361.50 / 363.14 | 884.20 / 901.91 / 911.36 | 119.84 / 60.00 / 0.05 |
| mnist · KMeans PCA32 | 95.48 / 95.53 / 159.92 | 16.88 / 16.92 / 15.11 | 98.31 / 98.34 / 160.34 | 2.75 / 2.72 / 0.03 |
| cifar · RidgeClassifier | 381.56 / 230.77 / 366.42 | 231.41 / 80.58 / 160.03 | 396.50 / 245.77 / 366.48 | 14.89 / 14.94 / 0.05 |
| esc · RidgeClassifier fold1 | 70.42 / 67.14 / 125.52 | 7.20 / 3.47 / 4.72 | 72.33 / 68.84 / 125.58 | 0.23 / 0.23 / 0.06 |
| esc · RidgeClassifier fold2 | 70.89 / 66.73 / 125.02 | 7.08 / 3.50 / 4.77 | 71.16 / 67.02 / 125.11 | 0.22 / 0.23 / 0.05 |
| esc · RidgeClassifier fold3 | 70.50 / 66.72 / 125.00 | 7.08 / 3.44 / 4.77 | 71.19 / 67.00 / 125.48 | 0.62 / 0.22 / 0.47 |
| esc · RidgeClassifier fold4 | 70.48 / 66.88 / 125.00 | 7.05 / 3.41 / 4.70 | 70.77 / 67.16 / 125.12 | 0.22 / 0.22 / 0.08 |
| esc · RidgeClassifier fold5 | 70.47 / 66.80 / 124.92 | 7.11 / 3.38 / 4.77 | 70.75 / 67.08 / 125.00 | 0.23 / 0.23 / 0.06 |
| mol · ExtraTreesClassifier (32 trees) | 130.98 / 130.45 / 178.47 | 35.56 / 34.88 / 18.39 | 135.08 / 134.55 / 180.52 | 3.95 / 3.98 / 1.94 |
| arxiv · RidgeClassifier | 527.08 / 321.05 / 522.45 | 328.00 / 121.77 / 267.94 | 531.67 / 321.31 / 522.52 | 0.22 / 0.22 / 0.05 |
| beir · TfidfTransformer | 91.09 / 91.25 / 127.88 | 22.64 / 22.73 / 11.94 | 148.02 / 148.09 / 182.64 | 54.91 / 54.86 / 54.73 |
| credit · LogisticRegression | 193.09 / 194.83 / 194.67 | 61.78 / 63.89 / 6.84 | 207.19 / 200.12 / 195.91 | 14.03 / 5.23 / 1.22 |
| ieee · LogisticRegression | 369.58 / 369.67 / 295.23 | 143.14 / 143.31 / 12.16 | 403.22 / 375.80 / 297.08 | 33.56 / 6.06 / 1.84 |
| porto · LogisticRegression | 551.75 / 551.81 / 396.62 | 224.09 / 224.25 / 12.22 | 605.64 / 557.95 / 398.50 | 53.81 / 6.08 / 1.86 |
| santander · LogisticRegression | 620.61 / 620.89 / 432.11 | 251.69 / 251.83 / 6.16 | 682.67 / 631.80 / 432.66 | 61.98 / 4.34 / 0.55 |
| olist · LogisticRegression | 107.70 / 107.94 / 142.80 | 23.16 / 23.39 / 2.58 | 110.47 / 110.75 / 142.84 | 2.70 / 2.75 / 0.03 |
| rossmann · Ridge | 328.09 / 284.77 / 320.22 | 179.05 / 136.12 / 114.91 | 337.67 / 293.61 / 320.66 | 9.47 / 8.75 / 0.39 |
| amazon · Ridge | 79.44 / 79.58 / 134.17 | 6.97 / 6.95 / 5.31 | 84.86 / 85.05 / 134.69 | 5.33 / 5.38 / 0.48 |
| m5 · Ridge | 147.52 / 114.69 / 170.61 | 53.48 / 20.67 / 19.83 | 147.73 / 114.86 / 177.20 | 0.12 / 0.09 / 6.56 |
| taxi · Ridge | 434.50 / 330.53 / 405.97 | 242.80 / 138.75 / 157.09 | 418.75 / 341.59 / 406.05 | 38.09 / 10.97 / 0.03 |

## Worker CPU time

Process CPU time across all worker threads during the same calls, excluding warm-up. The main table uses elapsed time.

The CPU clock brackets the elapsed interval. Its reported resolution is 1 µs. Very short calls can include appreciable clock overhead. CPU time can exceed elapsed time.

How often did new Rust use less time on the 69 batch cases? Both requires lower elapsed and CPU time on the same case. Ties count for neither clock. Joint wins above use elapsed time.

| Reference | Phase | Lower elapsed | Lower CPU | Both |
|---|---|---:|---:|---:|
| scikit-learn | Fit | 42 | 41 | 39 |
| scikit-learn | Response | 48 | 50 | 47 |
| Old Rust | Fit | 53 | 54 | 53 |
| Old Rust | Response | 56 | 60 | 55 |

CPU times in milliseconds, **old Rust / new Rust / Python**.

| Case | Fit CPU ms | Response CPU ms |
|---|---:|---:|
| cancer · LogisticRegression | 0.550 / 0.391 / 1.966 | 0.032 / 0.029 / 0.112 |
| cancer · ExtraTreesClassifier (32 trees) | 6.353 / 2.907 / 21.511 | 0.394 / 0.180 / 1.566 |
| cancer · HistGradientBoostingClassifier | 6.244 / 5.226 / 15.687 | 0.080 / 0.074 / 0.428 |
| concrete · Ridge | 0.037 / 0.055 / 0.663 | 0.020 / 0.020 / 0.127 |
| concrete · ExtraTreesRegressor (32 trees) | 28.641 / 29.072 / 46.296 | 1.265 / 0.435 / 2.330 |
| concrete · HistGradientBoostingRegressor | 5.033 / 3.792 / 17.424 | 0.440 / 0.233 / 0.622 |
| bike · Ridge | 0.487 / 0.461 / 1.311 | 0.036 / 0.034 / 0.128 |
| bike · Ridge calendar | 6.987 / 8.569 / 5.449 | 0.240 / 0.171 / 0.306 |
| bike · ExtraTreesRegressor (32 trees) | 355.954 / 309.551 / 280.962 | 31.124 / 7.232 / 8.454 |
| bike · HistGradientBoostingRegressor | 72.916 / 38.690 / 42.310 | 0.707 / 0.558 / 2.922 |
| housing · Ridge | 0.992 / 1.216 / 1.715 | 0.064 / 0.054 / 0.198 |
| housing · ExtraTreesRegressor (32 trees) | 876.044 / 883.456 / 734.356 | 37.185 / 17.253 / 34.606 |
| housing · HistGradientBoostingRegressor | 119.330 / 66.599 / 69.214 | 1.656 / 1.631 / 6.799 |
| bank · LogisticRegression | 24.985 / 23.477 / 19.044 | 0.604 / 0.373 / 0.411 |
| bank · ExtraTreesClassifier (32 trees) | 2,662.566 / 924.357 / 942.905 | 73.870 / 26.814 / 39.410 |
| bank · HistGradientBoostingClassifier | 853.931 / 569.962 / 447.810 | 3.196 / 3.088 / 16.939 |
| fraud · LogisticRegression | 222.187 / 172.572 / 134.865 | 2.280 / 1.344 / 1.467 |
| fraud · ExtraTreesClassifier (32 trees) | 10,174.961 / 2,409.671 / 5,148.110 | 300.608 / 115.260 / 108.940 |
| fraud · HistGradientBoostingClassifier | 1,924.142 / 1,808.968 / 1,017.971 | 25.509 / 26.896 / 36.026 |
| har · LogisticRegression | 4,420.092 / 897.935 / 415.408 | 12.660 / 1.855 / 1.289 |
| har · ExtraTreesClassifier (32 trees) | 751.171 / 447.471 / 555.992 | 16.685 / 13.845 / 14.390 |
| har · HistGradientBoostingClassifier | 4,727.227 / 3,845.917 / 3,352.178 | 9.604 / 8.928 / 28.714 |
| cover · LogisticRegression | 49,873.454 / 15,266.152 / 14,880.649 | 47.968 / 17.459 / 11.791 |
| fashion · RidgeClassifier | 35,257.732 / 237.863 / 258.927 | 11.071 / 5.974 / 3.923 |
| news · MultinomialNB | 5.453 / 5.940 / 9.373 | 20.059 / 7.813 / 5.483 |
| imdb · MultinomialNB | 6.441 / 5.693 / 4.496 | 16.210 / 13.623 / 11.520 |
| movies · Ridge | 75.600 / 75.714 / 25.279 | 0.116 / 0.112 / 0.113 |
| adult · LogisticRegression | 97.733 / 52.371 / 30.524 | 1.478 / 0.893 / 0.486 |
| ames · Ridge | 5.130 / 4.555 / 1.179 | 0.040 / 0.040 / 0.057 |
| ecg · ExtraTreesClassifier (32 trees) | 6.136 / 4.011 / 13.843 | 5.982 / 3.487 / 3.937 |
| energy · Ridge fold1 | 0.060 / 0.032 / 0.284 | 0.010 / 0.005 / 0.071 |
| energy · Ridge fold2 | 0.066 / 0.034 / 0.296 | 0.010 / 0.015 / 0.051 |
| energy · Ridge fold3 | 0.070 / 0.030 / 0.269 | 0.005 / 0.009 / 0.048 |
| energy · Ridge fold4 | 0.065 / 0.045 / 0.270 | 0.006 / 0.019 / 0.052 |
| energy · Ridge fold5 | 0.075 / 0.036 / 0.246 | 0.010 / 0.012 / 0.049 |
| thyroid · IsolationForest (64 trees) seed42 | 0.740 / 0.610 / 24.979 | 2.750 / 0.609 / 3.667 |
| thyroid · IsolationForest (64 trees) seed43 | 0.613 / 0.634 / 24.023 | 2.358 / 0.611 / 3.670 |
| thyroid · IsolationForest (64 trees) seed44 | 0.588 / 0.621 / 22.446 | 2.428 / 0.625 / 3.497 |
| shuttle · IsolationForest (64 trees) seed42 | 0.720 / 0.756 / 28.193 | 16.151 / 4.022 / 17.113 |
| shuttle · IsolationForest (64 trees) seed43 | 1.053 / 1.089 / 28.280 | 25.959 / 5.769 / 16.833 |
| shuttle · IsolationForest (64 trees) seed44 | 0.861 / 1.092 / 32.427 | 19.029 / 5.703 / 19.208 |
| veterans · LogisticRegression fold1 | 1.833 / 1.938 / 2.050 | 0.016 / 0.010 / 0.062 |
| veterans · LogisticRegression fold2 | 1.702 / 1.823 / 1.842 | 0.011 / 0.012 / 0.080 |
| veterans · LogisticRegression fold3 | 1.859 / 1.725 / 1.717 | 0.008 / 0.012 / 0.072 |
| veterans · LogisticRegression fold4 | 2.017 / 1.900 / 2.280 | 0.010 / 0.012 / 0.071 |
| veterans · LogisticRegression fold5 | 1.881 / 1.861 / 1.796 | 0.011 / 0.011 / 0.071 |
| digits · KMeans seed42 | 8.015 / 3.719 / 2.450 | 0.285 / 0.144 / 0.144 |
| digits · KMeans seed43 | 6.639 / 2.452 / 1.825 | 0.315 / 0.143 / 0.147 |
| digits · KMeans seed44 | 7.154 / 3.300 / 2.322 | 0.283 / 0.142 / 0.149 |
| mnist · KMeans pixels | 7,375.753 / 1,084.715 / 648.264 | 37.038 / 9.735 / 2.848 |
| mnist · KMeans PCA32 | 144.325 / 75.755 / 58.704 | 0.697 / 0.408 / 0.308 |
| cifar · RidgeClassifier | 1,590.878 / 13.934 / 24.946 | 1.958 / 0.802 / 0.693 |
| esc · RidgeClassifier fold1 | 30.616 / 1.137 / 2.117 | 0.248 / 0.168 / 0.151 |
| esc · RidgeClassifier fold2 | 21.018 / 0.642 / 1.570 | 0.189 / 0.091 / 0.105 |
| esc · RidgeClassifier fold3 | 18.790 / 0.622 / 1.545 | 0.170 / 0.086 / 0.133 |
| esc · RidgeClassifier fold4 | 19.788 / 0.601 / 1.290 | 0.161 / 0.083 / 0.115 |
| esc · RidgeClassifier fold5 | 17.416 / 0.577 / 1.259 | 0.156 / 0.080 / 0.106 |
| mol · ExtraTreesClassifier (32 trees) | 2,294.322 / 425.469 / 303.192 | 9.422 / 4.138 / 3.909 |
| arxiv · RidgeClassifier | 1,798.369 / 22.042 / 39.943 | 16.803 / 7.235 / 5.069 |
| beir · TfidfTransformer | 6.033 / 5.745 / 5.193 | 71.826 / 70.589 / 76.298 |
| credit · LogisticRegression | 102.749 / 79.934 / 79.725 | 1.040 / 0.722 / 0.744 |
| ieee · LogisticRegression | 1,303.065 / 1,000.955 / 654.868 | 2.196 / 1.555 / 1.212 |
| porto · LogisticRegression | 260.075 / 192.840 / 99.015 | 3.407 / 2.491 / 1.880 |
| santander · LogisticRegression | 210.134 / 127.957 / 62.183 | 7.770 / 3.646 / 1.680 |
| olist · LogisticRegression | 21.200 / 16.217 / 11.436 | 0.182 / 0.124 / 0.150 |
| rossmann · Ridge | 950.056 / 34.977 / 619.438 | 0.632 / 0.602 / 0.263 |
| amazon · Ridge | 1.546 / 1.601 / 3.348 | 0.403 / 0.347 / 0.352 |
| m5 · Ridge | 90.922 / 2.551 / 3.775 | 2.513 / 0.915 / 1.108 |
| taxi · Ridge | 21,778.355 / 19.294 / 19,834.166 | 6.491 / 3.848 / 1.234 |

The interleaved streams have one CPU measurement for the entire replay.

| Case | Replay CPU ms |
|---|---:|
| electricity · GaussianNB raw | 223.460 / 215.791 / 7,735.182 |
| electricity · GaussianNB history | 210.846 / 220.687 / 6,110.309 |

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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 515.5 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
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
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.586 (0.557–0.614) | 0.020 (0.013–0.027) | 0.176 | 63.5 | 63.8 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.418 (0.374–0.462) | 0.021 (0.008–0.035) | 0.188 | 63.1 | 63.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.944 (1.771–2.117) | 0.083 (0.072–0.094) | 0.729 | 119.1 | 119.1 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 7.670 (6.416–8.925) | 0.409 (0.384–0.434) | 3.587 | 63.8 | 64.2 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 2.931 (2.823–3.038) | 0.168 (0.144–0.192) | 1.471 | 64.6 | 64.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 21.823 (21.527–22.119) | 1.646 (1.431–1.860) | 14.435 | 127.9 | 128.0 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 6.470 (6.102–6.839) | 0.063 (0.061–0.065) | 0.554 | 62.6 | 62.9 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 5.300 (5.257–5.343) | 0.073 (0.058–0.087) | 0.639 | 63.5 | 63.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 16.069 (15.992–16.146) | 0.421 (0.375–0.467) | 3.691 | 127.1 | 127.1 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.035 (0.032–0.039) | 0.008 (0.003–0.012) | 0.038 | 62.8 | 63.1 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.041 (0.034–0.049) | 0.009 (0.004–0.013) | 0.042 | 62.9 | 63.2 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.713 (0.621–0.804) | 0.109 (0.068–0.151) | 0.530 | 119.2 | 119.3 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 29.372 (29.079–29.666) | 1.300 (1.196–1.404) | 6.310 | 65.7 | 67.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 30.058 (29.312–30.805) | 0.425 (0.363–0.487) | 2.062 | 65.6 | 67.0 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 47.652 (46.492–48.812) | 2.337 (2.274–2.400) | 11.346 | 130.5 | 130.9 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 5.082 (4.912–5.251) | 0.435 (0.305–0.566) | 2.114 | 63.3 | 63.5 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 3.894 (3.684–4.105) | 0.220 (0.205–0.235) | 1.068 | 63.4 | 63.6 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 18.450 (17.212–19.687) | 0.608 (0.579–0.636) | 2.949 | 127.9 | 127.9 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.505 (0.491–0.519) | 0.025 (0.023–0.027) | 0.007 | 64.3 | 65.4 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.442 (0.422–0.461) | 0.024 (0.021–0.027) | 0.007 | 64.5 | 64.8 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.292 (1.176–1.409) | 0.114 (0.088–0.141) | 0.033 | 119.6 | 120.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 7.116 (6.608–7.623) | 0.197 (0.136–0.258) | 0.057 | 81.4 | 83.6 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 8.882 (8.530–9.234) | 0.168 (0.164–0.173) | 0.048 | 82.0 | 83.8 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 7.310 (6.040–8.580) | 0.356 (0.311–0.400) | 0.102 | 136.6 | 136.8 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 376.697 (372.442–380.951) | 33.010 (32.639–33.381) | 9.497 | 81.5 | 94.2 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 322.655 (314.007–331.303) | 8.187 (7.452–8.923) | 2.355 | 80.1 | 92.6 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 291.771 (284.899–298.644) | 8.659 (8.274–9.044) | 2.491 | 158.1 | 167.1 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 74.986 (74.809–75.162) | 0.749 (0.651–0.847) | 0.215 | 64.8 | 66.6 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 66.469 (53.986–78.953) | 0.543 (0.518–0.567) | 0.156 | 64.9 | 66.4 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 44.093 (43.995–44.192) | 2.972 (2.941–3.002) | 0.855 | 127.9 | 128.4 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 1.200 (0.985–1.415) | 0.050 (0.047–0.054) | 0.012 | 66.4 | 67.0 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 1.354 (1.124–1.585) | 0.053 (0.046–0.059) | 0.013 | 66.7 | 68.7 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.781 (1.408–2.155) | 0.190 (0.118–0.263) | 0.046 | 122.5 | 124.0 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 902.957 (849.258–956.655) | 38.191 (36.465–39.916) | 9.252 | 85.2 | 96.5 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 976.638 (957.850–995.427) | 17.714 (16.458–18.970) | 4.291 | 83.7 | 96.6 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 1,090.782 (760.973–1,420.590) | 46.289 (34.455–58.124) | 11.214 | 167.5 | 178.6 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 124.208 (120.816–127.599) | 1.698 (1.627–1.770) | 0.411 | 67.3 | 69.6 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 69.243 (68.118–70.369) | 1.675 (1.650–1.700) | 0.406 | 67.6 | 70.4 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 70.648 (69.252–72.043) | 6.923 (6.669–7.176) | 1.677 | 129.4 | 130.0 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 25.668 (25.288–26.047) | 0.612 (0.419–0.805) | 0.068 | 96.3 | 100.6 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 40.477 (34.527–46.427) | 1.404 (0.911–1.897) | 0.155 | 96.2 | 101.2 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 20.158 (18.624–21.691) | 0.392 (0.329–0.454) | 0.043 | 139.1 | 139.4 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 3,661.049 (3,646.169–3,675.929) | 81.686 (81.393–81.979) | 9.033 | 103.3 | 99.6 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 2,279.576 (1,803.200–2,755.952) | 30.638 (27.989–33.286) | 3.388 | 103.7 | 100.6 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 1,492.329 (1,061.625–1,923.033) | 53.665 (47.198–60.132) | 5.934 | 169.6 | 172.8 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 1,316.438 (1,150.674–1,482.202) | 3.434 (2.974–3.894) | 0.380 | 99.3 | 104.9 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 865.910 (713.740–1,018.081) | 3.081 (3.079–3.083) | 0.341 | 99.3 | 105.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 733.816 (601.144–866.487) | 59.842 (19.955–99.729) | 6.617 | 151.9 | 152.7 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 292.454 (271.849–313.060) | 2.621 (2.402–2.840) | 0.046 | 193.0 | 214.0 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 201.634 (194.500–208.768) | 1.278 (1.266–1.291) | 0.022 | 196.3 | 204.6 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 187.119 (181.416–192.822) | 1.915 (1.589–2.240) | 0.034 | 202.2 | 205.5 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 12,368.967 (9,853.664–14,884.271) | 306.018 (302.930–309.105) | 5.372 | 206.3 | 233.0 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 2,513.131 (2,505.974–2,520.288) | 185.261 (179.001–191.521) | 3.252 | 206.9 | 225.0 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 5,524.005 (5,465.263–5,582.746) | 110.717 (109.163–112.271) | 1.944 | 265.6 | 276.1 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 2,030.019 (2,011.099–2,048.939) | 26.277 (26.091–26.463) | 0.461 | 209.3 | 234.8 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 1,884.360 (1,862.213–1,906.508) | 27.387 (27.047–27.727) | 0.481 | 208.1 | 236.6 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 1,054.415 (1,012.071–1,096.760) | 37.154 (36.958–37.351) | 0.652 | 271.1 | 280.6 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 4,553.314 (4,304.394–4,802.235) | 12.841 (12.759–12.922) | 4.357 | 139.5 | 152.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 916.934 (908.461–925.407) | 1.858 (1.839–1.877) | 0.630 | 139.5 | 144.5 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 422.848 (416.806–428.890) | 1.276 (1.238–1.315) | 0.433 | 166.9 | 168.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 765.568 (748.958–782.178) | 16.817 (16.408–17.226) | 5.706 | 142.9 | 157.0 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 479.592 (472.974–486.210) | 14.826 (14.517–15.134) | 5.031 | 142.2 | 156.5 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 582.492 (578.595–586.389) | 14.689 (14.656–14.723) | 4.985 | 192.9 | 177.5 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 4,885.476 (4,838.628–4,932.324) | 9.747 (9.572–9.922) | 3.307 | 144.6 | 158.4 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 3,914.338 (3,855.832–3,972.844) | 8.943 (8.937–8.949) | 3.035 | 145.3 | 158.4 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 3,456.918 (3,421.173–3,492.662) | 29.617 (29.118–30.115) | 10.050 | 210.5 | 215.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 52,840.543 (51,581.902–54,099.185) | 49.751 (49.218–50.283) | 0.428 | 518.0 | 555.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 15,837.683 (15,732.091–15,943.275) | 18.229 (17.818–18.639) | 0.157 | 517.3 | 528.5 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 17,196.596 (15,162.149–19,231.043) | 11.980 (11.978–11.983) | 0.103 | 423.4 | 436.6 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 35,315.836 (34,695.408–35,936.264) | 11.059 (11.044–11.073) | 1.106 | 1578.2 | 1637.7 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 239.190 (192.009–286.371) | 5.964 (5.934–5.993) | 0.596 | 858.9 | 919.9 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 264.016 (252.000–276.032) | 3.943 (3.835–4.051) | 0.394 | 1293.2 | 1295.4 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 5.550 (5.385–5.716) | 20.152 (18.521–21.782) | 2.675 | 112.3 | 118.7 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 5.929 (5.737–6.121) | 7.808 (7.335–8.281) | 1.037 | 112.8 | 118.9 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 9.364 (9.133–9.595) | 5.472 (5.368–5.576) | 0.726 | 155.7 | 158.7 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 6.429 (6.379–6.480) | 16.199 (16.132–16.265) | 0.648 | 219.9 | 220.6 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 5.670 (5.643–5.696) | 13.617 (13.524–13.710) | 0.545 | 194.1 | 194.5 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 4.494 (4.327–4.662) | 11.515 (11.497–11.533) | 0.461 | 188.2 | 189.3 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 75.638 (75.276–76.000) | 0.109 (0.109–0.110) | 0.005 | 71.1 | 71.3 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 75.749 (74.769–76.730) | 0.103 (0.101–0.105) | 0.005 | 71.5 | 71.7 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 25.821 (24.188–27.453) | 0.098 (0.090–0.107) | 0.005 | 127.2 | 128.5 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 97.642 (96.141–99.142) | 1.462 (1.270–1.654) | 0.090 | 131.2 | 144.9 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 52.214 (51.721–52.707) | 0.821 (0.805–0.836) | 0.050 | 131.5 | 135.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 30.557 (29.936–31.178) | 0.473 (0.445–0.502) | 0.029 | 160.3 | 160.3 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 5.118 (5.115–5.121) | 0.032 (0.030–0.033) | 0.109 | 69.5 | 69.8 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 4.546 (4.543–4.549) | 0.030 (0.026–0.033) | 0.102 | 69.5 | 69.8 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 1.167 (1.134–1.200) | 0.049 (0.046–0.053) | 0.169 | 125.5 | 125.5 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 6.127 (6.004–6.249) | 5.953 (5.672–6.235) | 1.323 | 68.9 | 74.1 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 4.001 (3.943–4.059) | 3.474 (3.417–3.532) | 0.772 | 69.0 | 74.3 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 13.847 (13.436–14.258) | 3.926 (3.853–3.998) | 0.872 | 132.0 | 134.5 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.051 (0.050–0.052) | 0.004 (0.002–0.005) | 0.020 | 62.2 | 62.4 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.023 (0.021–0.025) | 0.004 (0.002–0.006) | 0.023 | 62.8 | 63.0 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.273 (0.237–0.309) | 0.062 (0.042–0.083) | 0.324 | 118.6 | 118.7 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.056 (0.050–0.063) | 0.004 (0.002–0.006) | 0.022 | 62.0 | 62.2 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.025 (0.020–0.030) | 0.006 (0.003–0.010) | 0.033 | 62.4 | 62.6 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.286 (0.242–0.331) | 0.044 (0.034–0.055) | 0.231 | 118.5 | 118.5 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.060 (0.060–0.061) | 0.004 (0.002–0.005) | 0.029 | 62.3 | 62.6 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.029 (0.026–0.032) | 0.004 (0.002–0.006) | 0.029 | 62.2 | 62.4 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.259 (0.230–0.288) | 0.041 (0.031–0.051) | 0.320 | 118.5 | 118.5 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.055 (0.052–0.058) | 0.005 (0.002–0.008) | 0.039 | 62.1 | 62.3 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.035 (0.022–0.049) | 0.006 (0.002–0.010) | 0.049 | 62.3 | 62.5 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.259 (0.229–0.288) | 0.043 (0.033–0.054) | 0.339 | 118.8 | 118.9 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.064 (0.053–0.075) | 0.004 (0.002–0.006) | 0.030 | 62.1 | 62.3 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.024 (0.019–0.030) | 0.004 (0.002–0.005) | 0.029 | 62.2 | 62.4 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.236 (0.213–0.260) | 0.043 (0.032–0.053) | 0.334 | 118.3 | 118.4 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 0.748 (0.716–0.780) | 2.850 (2.716–2.983) | 1.957 | 62.5 | 62.7 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 0.602 (0.582–0.621) | 0.602 (0.601–0.603) | 0.414 | 62.5 | 62.8 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 25.003 (24.194–25.812) | 3.659 (3.655–3.663) | 2.513 | 128.1 | 128.3 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 0.604 (0.584–0.624) | 2.352 (2.337–2.368) | 1.640 | 62.4 | 62.6 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 0.637 (0.601–0.672) | 0.602 (0.601–0.604) | 0.420 | 62.3 | 62.6 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 24.027 (23.844–24.210) | 3.660 (3.649–3.671) | 2.552 | 127.9 | 128.1 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 0.579 (0.555–0.603) | 2.420 (2.396–2.444) | 1.678 | 62.5 | 62.7 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 0.620 (0.591–0.650) | 0.616 (0.614–0.619) | 0.428 | 62.5 | 62.8 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 22.455 (22.291–22.618) | 3.487 (3.487–3.487) | 2.418 | 128.0 | 128.2 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 0.711 (0.690–0.732) | 16.140 (16.074–16.207) | 1.644 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 0.746 (0.725–0.768) | 4.012 (3.973–4.051) | 0.409 | 68.4 | 69.4 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 28.203 (28.042–28.363) | 17.110 (17.021–17.198) | 1.743 | 133.0 | 133.2 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 1.040 (0.971–1.109) | 26.217 (25.897–26.537) | 2.670 | 69.0 | 69.9 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 1.076 (1.046–1.106) | 5.755 (5.709–5.801) | 0.586 | 68.5 | 69.5 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 28.361 (28.345–28.377) | 16.856 (16.488–17.225) | 1.717 | 132.8 | 133.6 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 0.850 (0.822–0.879) | 19.026 (18.904–19.148) | 1.938 | 68.3 | 69.3 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 1.079 (1.045–1.112) | 5.690 (5.669–5.711) | 0.579 | 68.1 | 69.1 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 32.582 (32.334–32.830) | 19.242 (19.140–19.343) | 1.960 | 134.6 | 136.8 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 1.811 (1.806–1.816) | 0.006 (0.005–0.008) | 0.219 | 64.5 | 64.7 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 1.911 (1.795–2.027) | 0.004 (0.002–0.005) | 0.138 | 64.8 | 66.3 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 2.038 (1.996–2.080) | 0.054 (0.044–0.064) | 1.931 | 119.1 | 119.2 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 1.682 (1.660–1.705) | 0.004 (0.002–0.007) | 0.155 | 64.4 | 64.7 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 1.804 (1.789–1.819) | 0.006 (0.003–0.009) | 0.206 | 64.8 | 65.0 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 1.828 (1.778–1.879) | 0.070 (0.047–0.093) | 2.516 | 119.3 | 119.4 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 1.836 (1.736–1.936) | 0.005 (0.002–0.007) | 0.168 | 64.5 | 64.8 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 1.706 (1.696–1.716) | 0.005 (0.002–0.008) | 0.191 | 64.9 | 65.1 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 1.715 (1.691–1.740) | 0.066 (0.042–0.091) | 2.448 | 119.2 | 119.2 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 1.986 (1.971–2.002) | 0.003 (0.002–0.004) | 0.113 | 64.6 | 64.8 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 1.868 (1.852–1.884) | 0.006 (0.003–0.009) | 0.205 | 64.8 | 65.0 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 2.272 (2.141–2.403) | 0.064 (0.046–0.082) | 2.381 | 119.5 | 119.5 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 1.863 (1.835–1.890) | 0.005 (0.002–0.007) | 0.178 | 64.8 | 65.0 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 1.826 (1.815–1.837) | 0.004 (0.002–0.006) | 0.149 | 64.8 | 65.0 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 1.786 (1.676–1.896) | 0.060 (0.043–0.077) | 2.226 | 119.0 | 119.1 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 173.368 (171.989–174.747) | 42.808 (42.263–43.354) | 0.966 | shared 66.0 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 167.187 (165.689–168.685) | 41.629 (41.376–41.883) | 0.939 | shared 66.0 | — |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 5,478.633 (4,515.087–6,442.179) | 2,380.860 (1,969.402–2,792.317) | 53.729 | shared 110.9 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 165.608 (162.453–168.764) | 38.469 (37.754–39.183) | 0.868 | shared 64.3 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 173.379 (171.384–175.375) | 40.038 (39.530–40.545) | 0.904 | shared 64.7 | — |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 4,248.625 (4,214.893–4,282.356) | 1,853.845 (1,837.125–1,870.566) | 41.836 | shared 108.8 | — |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 7.836 (7.792–7.879) | 0.277 (0.275–0.279) | 0.154 | 65.0 | 65.3 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 3.547 (3.525–3.569) | 0.135 (0.130–0.140) | 0.075 | 65.1 | 65.4 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 2.438 (2.384–2.493) | 0.137 (0.114–0.159) | 0.076 | 128.9 | 129.0 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 6.433 (6.224–6.641) | 0.310 (0.300–0.319) | 0.172 | 65.1 | 66.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 2.339 (2.334–2.344) | 0.135 (0.130–0.139) | 0.075 | 65.0 | 65.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 1.818 (1.792–1.843) | 0.139 (0.126–0.153) | 0.078 | 129.1 | 129.2 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 6.974 (6.907–7.042) | 0.275 (0.273–0.277) | 0.153 | 65.0 | 65.3 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 3.149 (3.140–3.159) | 0.134 (0.128–0.140) | 0.075 | 65.1 | 65.4 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 2.312 (2.292–2.331) | 0.142 (0.120–0.165) | 0.079 | 128.9 | 129.0 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 7,385.918 (7,340.717–7,431.118) | 37.002 (36.844–37.159) | 3.700 | 842.1 | 884.2 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 1,084.780 (1,082.486–1,087.074) | 9.726 (9.513–9.939) | 0.973 | 841.8 | 901.9 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 649.579 (627.730–671.429) | 2.834 (2.803–2.865) | 0.283 | 909.3 | 911.4 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 143.973 (143.799–144.147) | 0.683 (0.678–0.688) | 0.068 | 95.5 | 98.3 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 75.410 (74.658–76.162) | 0.396 (0.395–0.397) | 0.040 | 95.5 | 98.3 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 58.711 (57.614–59.809) | 0.299 (0.297–0.301) | 0.030 | 159.9 | 160.3 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 1,591.994 (1,575.728–1,608.260) | 1.946 (1.925–1.966) | 0.195 | 381.6 | 396.5 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 13.924 (13.876–13.971) | 0.795 (0.786–0.804) | 0.080 | 230.8 | 245.8 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 24.939 (24.634–25.245) | 0.684 (0.663–0.705) | 0.068 | 366.4 | 366.5 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 30.977 (30.972–30.981) | 0.233 (0.215–0.252) | 0.583 | 70.4 | 72.3 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 1.171 (1.044–1.299) | 0.160 (0.155–0.166) | 0.401 | 67.1 | 68.8 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 2.106 (2.057–2.154) | 0.141 (0.128–0.154) | 0.353 | 125.5 | 125.6 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 21.016 (20.936–21.096) | 0.181 (0.172–0.190) | 0.453 | 70.9 | 71.2 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 0.628 (0.604–0.651) | 0.080 (0.077–0.082) | 0.199 | 66.7 | 67.0 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 1.559 (1.455–1.663) | 0.096 (0.089–0.103) | 0.240 | 125.0 | 125.1 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 18.788 (18.586–18.991) | 0.162 (0.150–0.173) | 0.405 | 70.5 | 71.2 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 0.611 (0.586–0.636) | 0.079 (0.077–0.081) | 0.197 | 66.7 | 67.0 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 1.533 (1.414–1.652) | 0.123 (0.091–0.154) | 0.307 | 125.0 | 125.5 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 19.786 (19.722–19.850) | 0.153 (0.150–0.156) | 0.383 | 70.5 | 70.8 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 0.593 (0.578–0.608) | 0.076 (0.072–0.081) | 0.191 | 66.9 | 67.2 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.277 (1.221–1.333) | 0.108 (0.089–0.127) | 0.269 | 125.0 | 125.1 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 17.412 (17.335–17.488) | 0.149 (0.144–0.153) | 0.372 | 70.5 | 70.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.569 (0.556–0.582) | 0.075 (0.073–0.076) | 0.186 | 66.8 | 67.1 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 1.249 (1.200–1.298) | 0.100 (0.085–0.114) | 0.249 | 124.9 | 125.0 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 2,296.174 (2,295.132–2,297.216) | 9.410 (9.347–9.473) | 2.288 | 131.0 | 135.1 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 425.680 (415.165–436.194) | 4.126 (4.103–4.149) | 1.003 | 130.5 | 134.5 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 303.407 (286.938–319.876) | 3.902 (3.879–3.926) | 0.949 | 178.5 | 180.5 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 1,800.639 (1,705.076–1,896.203) | 16.797 (16.703–16.890) | 0.346 | 527.1 | 531.7 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 22.037 (21.903–22.172) | 7.224 (7.196–7.251) | 0.149 | 321.0 | 321.3 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 39.982 (39.647–40.317) | 5.061 (5.044–5.079) | 0.104 | 522.5 | 522.5 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 6.027 (5.901–6.153) | 71.852 (71.819–71.885) | 239.507 | 91.1 | 148.0 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 5.746 (5.663–5.830) | 70.675 (70.529–70.821) | 235.583 | 91.2 | 148.1 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 5.182 (5.141–5.223) | 76.356 (75.956–76.756) | 254.520 | 127.9 | 182.6 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 102.694 (101.370–104.019) | 1.026 (1.020–1.032) | 0.017 | 193.1 | 207.2 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 79.930 (79.901–79.960) | 0.684 (0.663–0.705) | 0.011 | 194.8 | 200.1 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 79.763 (77.543–81.983) | 0.730 (0.695–0.765) | 0.012 | 194.7 | 195.9 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 1,303.488 (1,300.814–1,306.161) | 2.181 (2.166–2.196) | 0.018 | 369.6 | 403.2 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 1,001.294 (981.648–1,020.939) | 1.479 (1.457–1.500) | 0.013 | 369.7 | 375.8 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 655.352 (624.662–686.043) | 1.200 (1.183–1.216) | 0.010 | 295.2 | 297.1 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 260.162 (258.789–261.535) | 3.391 (3.388–3.394) | 0.028 | 551.8 | 605.6 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 192.869 (187.892–197.845) | 2.375 (2.368–2.381) | 0.020 | 551.8 | 558.0 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 99.029 (98.808–99.250) | 1.871 (1.801–1.940) | 0.016 | 396.6 | 398.5 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 210.638 (201.616–219.660) | 8.056 (6.388–9.723) | 0.201 | 620.6 | 682.7 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 128.753 (126.608–130.897) | 3.486 (3.395–3.576) | 0.087 | 620.9 | 631.8 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 64.635 (54.386–74.884) | 1.668 (1.644–1.691) | 0.042 | 432.1 | 432.7 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 21.146 (20.963–21.330) | 0.174 (0.167–0.180) | 0.018 | 107.7 | 110.5 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 16.171 (16.085–16.257) | 0.115 (0.111–0.118) | 0.012 | 107.9 | 110.8 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 11.426 (11.335–11.517) | 0.141 (0.129–0.153) | 0.015 | 142.8 | 142.8 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 950.982 (937.274–964.690) | 0.622 (0.618–0.627) | 0.013 | 328.1 | 337.7 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 34.980 (34.289–35.671) | 0.593 (0.558–0.627) | 0.013 | 284.8 | 293.6 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 619.646 (617.614–621.677) | 0.254 (0.248–0.260) | 0.005 | 320.2 | 320.7 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 1.529 (1.517–1.541) | 0.398 (0.369–0.428) | 0.004 | 79.4 | 84.9 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 1.587 (1.556–1.618) | 0.341 (0.330–0.353) | 0.003 | 79.6 | 85.0 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 3.336 (3.293–3.378) | 0.343 (0.337–0.350) | 0.003 | 134.2 | 134.7 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 90.968 (89.305–92.632) | 2.504 (2.502–2.505) | 0.082 | 147.5 | 147.7 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 2.539 (2.464–2.614) | 0.904 (0.898–0.909) | 0.030 | 114.7 | 114.9 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 3.767 (3.729–3.805) | 1.099 (1.038–1.161) | 0.036 | 170.6 | 177.2 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 22,615.572 (21,364.143–23,867.001) | 6.788 (6.776–6.800) | 0.010 | 434.5 | 418.8 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 19.296 (19.108–19.484) | 3.834 (3.798–3.869) | 0.005 | 330.5 | 341.6 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 19,879.681 (19,530.226–20,229.137) | 1.224 (1.218–1.230) | 0.002 | 406.0 | 406.0 |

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
