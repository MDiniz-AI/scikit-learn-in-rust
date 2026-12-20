# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `66cd9b51909798451890e42ff91f0d57c58b7b59` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 45 / 0 / 26 | 55 / 0 / 16 |
| All (71) | Fit | 39 / 0 / 32 | 58 / 0 / 13 |
| All (71) | Peak worker RSS | 64 / 0 / 7 | 44 / 1 / 26 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 45 / 0 / 25 | 54 / 0 / 16 |
| Without Taxi (70) | Fit | 38 / 0 / 32 | 57 / 0 / 13 |
| Without Taxi (70) | Peak worker RSS | 63 / 0 / 7 | 43 / 1 / 26 |

### Which cases met all four conditions?

Each column shows **equal or better quality / also faster fit and response / also lower peak RSS**. All conditions must hold on the same case against the same reference. Ties count for quality only.

| Estimator | Cases | vs. scikit-learn | vs. old Rust |
|---|---:|---:|---:|
| All | 71 | 58 / 24 / 24 | 70 / 47 / 32 |
| Without Taxi | 70 | 57 / 24 / 24 | 69 / 46 / 31 |
| ExtraTreesClassifier | 6 | 2 / 1 / 1 | 6 / 6 / 5 |
| ExtraTreesRegressor | 3 | 2 / 1 / 1 | 3 / 3 / 1 |
| GaussianNB | 2 | 2 / 2 / 2 | 2 / 1 / 1 |
| HistGradientBoostingClassifier | 4 | 4 / 1 / 1 | 4 / 3 / 2 |
| HistGradientBoostingRegressor | 3 | 3 / 1 / 1 | 3 / 1 / 1 |
| IsolationForest | 6 | 3 / 1 / 1 | 6 / 3 / 3 |
| KMeans | 5 | 5 / 0 / 0 | 5 / 5 / 3 |
| LogisticRegression | 16 | 11 / 3 / 3 | 16 / 10 / 4 |
| MultinomialNB | 2 | 2 / 0 / 0 | 2 / 1 / 1 |
| Ridge | 15 | 15 / 8 / 8 | 14 / 6 / 3 |
| RidgeClassifier | 8 | 8 / 6 / 6 | 8 / 8 / 8 |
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
| Response (ms) | cover · LogisticRegression | 23.377 | 12.851 | 10.526 |
| Response (ms) | mnist · KMeans pixels | 9.857 | 2.706 | 7.151 |
| Response (ms) | beir · TfidfTransformer | 98.578 | 91.745 | 6.833 |
| Response (ms) | taxi · Ridge | 7.500 | 2.853 | 4.647 |
| Response (ms) | news · MultinomialNB | 7.872 | 4.619 | 3.252 |
| Fit (ms) | cover · LogisticRegression | 17,744.945 | 15,218.455 | 2,526.490 |
| Fit (ms) | mnist · KMeans pixels | 1,766.862 | 584.823 | 1,182.040 |
| Fit (ms) | har · HistGradientBoostingClassifier | 2,600.264 | 1,917.086 | 683.178 |
| Fit (ms) | har · LogisticRegression | 757.557 | 243.553 | 514.004 |
| Fit (ms) | fraud · HistGradientBoostingClassifier | 958.781 | 582.798 | 375.984 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 687.547 | 435.562 | 251.984 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 604.625 | 399.109 | 205.516 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 571.344 | 437.000 | 134.344 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 400.891 | 299.562 | 101.328 |
| Peak worker RSS (MiB) | credit · LogisticRegression | 209.312 | 201.906 | 7.406 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.273 / 0.228 / 1.187 | 0.006 / 0.008 / 0.053 | 61.2 / 61.0 / 118.5 | 1.19× / 0.78× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 4.955 / 2.028 / 15.854 | 0.306 / 0.155 / 0.951 | 61.9 / 62.0 / 127.4 | 2.44× / 1.97× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 3.539 / 3.186 / 8.271 | 0.046 / 0.042 / 0.194 | 61.0 / 61.0 / 126.9 | 1.11× / 1.08× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.022 / 0.021 / 0.294 | 0.004 / 0.004 / 0.061 | 60.5 / 60.6 / 118.1 | 1.04× / 1.02× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 19.376 / 19.112 / 32.783 | 0.828 / 0.280 / 1.890 | 64.6 / 63.9 / 131.2 | 1.01× / 2.96× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 4.625 / 2.688 / 9.324 | 0.177 / 0.222 / 0.362 | 60.9 / 61.0 / 127.1 | 1.72× / 0.79× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.355 / 0.414 / 1.320 | 0.023 / 0.022 / 0.145 | 62.7 / 63.0 / 119.2 | 0.86× / 1.06× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 6.603 / 8.426 / 3.844 | 0.185 / 0.238 / 0.156 | 82.2 / 81.7 / 136.6 | 0.78× / 0.78× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 333.830 / 291.250 / 289.815 | 31.727 / 5.890 / 7.216 | 85.9 / 90.2 / 158.5 | 1.15× / 5.39× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 92.727 / 61.360 / 37.128 | 0.751 / 0.533 / 2.265 | 64.8 / 64.7 / 128.2 | 1.51× / 1.41× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 0.845 / 0.969 / 0.916 | 0.041 / 0.040 / 0.072 | 64.9 / 67.0 / 121.8 | 0.87× / 1.01× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 787.453 / 669.504 / 474.443 | 35.767 / 10.294 / 21.797 | 94.0 / 95.8 / 186.1 | 1.18× / 3.47× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 123.962 / 69.773 / 54.201 | 1.229 / 1.269 / 5.328 | 68.0 / 68.0 / 129.9 | 1.78× / 0.97× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 23.307 / 16.819 / 12.151 | 0.382 / 0.288 / 0.205 | 99.5 / 99.9 / 136.7 | 1.39× / 1.32× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 1,434.769 / 564.708 / 529.113 | 31.793 / 14.749 / 22.629 | 110.2 / 108.8 / 169.9 | 2.54× / 2.16× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 631.411 / 635.891 / 359.073 | 1.962 / 2.727 / 12.541 | 101.4 / 104.0 / 153.0 | 0.99× / 0.72× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 136.281 / 115.955 / 80.109 | 1.157 / 1.054 / 0.872 | 206.2 / 206.9 / 206.4 | 1.18× / 1.10× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 5,006.423 / 1,749.487 / 3,521.012 | 171.583 / 90.340 / 103.617 | 224.7 / 214.5 / 270.3 | 2.86× / 1.90× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 1,010.826 / 958.781 / 582.798 | 13.482 / 13.343 / 22.481 | 218.6 / 220.4 / 266.5 | 1.05× / 1.01× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 2,565.436 / 757.557 / 243.553 | 7.713 / 1.727 / 0.640 | 150.6 / 150.3 / 164.8 | 3.39× / 4.47× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 612.011 / 278.592 / 362.054 | 15.138 / 7.990 / 9.618 | 154.8 / 153.2 / 200.6 | 2.20× / 1.89× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 2,760.043 / 2,600.264 / 1,917.086 | 6.887 / 5.095 / 9.667 | 156.3 / 155.3 / 202.3 | 1.06× / 1.35× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 55,489.096 / 17,744.945 / 15,218.455 | 60.171 / 23.377 / 12.851 | 550.0 / 571.3 / 437.0 | 3.13× / 2.57× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 57,821.099 / 141.946 / 328.242 | 13.700 / 3.576 / 5.466 | 1606.5 / 917.7 / 1293.1 | 407.35× / 3.83× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 6.762 / 7.214 / 7.927 | 20.168 / 7.872 / 4.619 | 116.9 / 116.8 / 157.9 | 0.94× / 2.56× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 6.923 / 5.744 / 5.366 | 16.737 / 14.206 / 11.485 | 219.1 / 192.7 / 189.1 | 1.21× / 1.18× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 78.033 / 80.366 / 24.023 | 0.110 / 0.107 / 0.096 | 69.7 / 69.6 / 125.5 | 0.97× / 1.02× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 77.338 / 50.601 / 31.135 | 1.003 / 0.846 / 0.422 | 142.9 / 143.0 / 159.0 | 1.53× / 1.18× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 5.139 / 5.088 / 1.274 | 0.033 / 0.036 / 0.050 | 68.1 / 68.6 / 125.4 | 1.01× / 0.91× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 6.883 / 4.345 / 14.544 | 6.347 / 3.782 / 4.280 | 72.6 / 72.4 / 134.3 | 1.58× / 1.68× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.063 / 0.022 / 0.252 | 0.005 / 0.004 / 0.043 | 60.7 / 61.2 / 118.3 | 2.88× / 1.10× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 0.689 / 0.657 / 24.456 | 2.584 / 2.588 / 3.665 | 61.1 / 61.3 / 128.1 | 1.05× / 1.00× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 0.759 / 0.733 / 27.447 | 17.137 / 17.412 / 16.557 | 67.9 / 67.6 / 132.8 | 1.03× / 1.04× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 1.834 / 1.870 / 1.797 | 0.006 / 0.006 / 0.063 | 63.3 / 63.3 / 118.9 | 1.01× / 0.99× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 166.178 / 175.763 / 5,308.391 | 41.012 / 43.044 / 2,306.515 | 64.3 / 64.3 / 110.3 | 0.95× / 0.95× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 175.985 / 165.917 / 4,362.956 | 40.524 / 38.825 / 1,902.093 | 63.0 / 62.6 / 108.2 | 1.06× / 1.04× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 7.395 / 3.435 / 2.597 | 0.278 / 0.153 / 0.135 | 63.8 / 64.6 / 128.9 | 2.15× / 1.81× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 9,572.211 / 1,766.862 / 584.823 | 40.156 / 9.857 / 2.706 | 902.1 / 900.1 / 910.8 | 5.42× / 4.07× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 139.751 / 75.577 / 62.133 | 0.670 / 0.427 / 0.326 | 96.8 / 96.7 / 159.8 | 1.85× / 1.57× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 1,673.395 / 15.134 / 55.594 | 2.397 / 0.979 / 1.640 | 394.9 / 244.0 / 369.4 | 110.57× / 2.45× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 30.851 / 1.002 / 2.793 | 0.245 / 0.120 / 0.164 | 75.9 / 67.8 / 130.4 | 31.51× / 2.03× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 3,112.136 / 637.047 / 634.963 | 15.259 / 6.032 / 6.306 | 135.1 / 135.0 / 183.8 | 4.89× / 2.53× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 2,198.804 / 26.857 / 54.744 | 23.225 / 9.920 / 7.116 | 530.3 / 321.7 / 524.8 | 81.87× / 2.34× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 7.808 / 7.881 / 6.637 | 88.073 / 98.578 / 91.745 | 145.8 / 146.8 / 182.4 | 0.99× / 0.89× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 136.901 / 114.690 / 103.084 | 1.288 / 1.162 / 0.865 | 211.9 / 209.3 / 201.9 | 1.19× / 1.11× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 1,456.960 / 1,459.301 / 1,484.986 | 2.498 / 2.495 / 2.609 | 401.7 / 400.9 / 299.6 | 1.00× / 1.00× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 538.913 / 277.791 / 166.168 | 6.958 / 4.789 / 2.829 | 605.1 / 604.6 / 399.1 | 1.94× / 1.45× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 294.237 / 163.952 / 82.849 | 6.928 / 5.113 / 2.581 | 687.0 / 687.5 / 435.6 | 1.79× / 1.35× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 32.636 / 26.619 / 19.441 | 0.260 / 0.277 / 0.203 | 110.3 / 112.8 / 146.0 | 1.23× / 0.94× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 1,659.750 / 57.999 / 1,628.856 | 0.972 / 1.234 / 0.905 | 336.3 / 292.7 / 320.5 | 28.62× / 0.79× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 2.052 / 2.517 / 4.763 | 0.543 / 0.527 / 0.529 | 84.4 / 84.0 / 134.6 | 0.82× / 1.03× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 176.828 / 5.082 / 7.238 | 4.812 / 2.647 / 1.745 | 147.1 / 114.1 / 177.5 | 34.80× / 1.82× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 34,555.588 / 39.704 / 34,883.425 | 9.480 / 7.500 / 2.853 | 434.4 / 340.3 / 405.9 | 870.32× / 1.26× |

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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 431.4 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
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
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.273 (0.261–0.285) | 0.006 (0.004–0.008) | 0.053 | 60.9 | 61.2 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.228 (0.201–0.256) | 0.008 (0.004–0.011) | 0.068 | 60.6 | 61.0 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 1.187 (1.055–1.320) | 0.053 (0.045–0.061) | 0.465 | 118.5 | 118.5 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 4.955 (4.868–5.041) | 0.306 (0.303–0.308) | 2.683 | 61.4 | 61.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 2.028 (1.900–2.156) | 0.155 (0.137–0.173) | 1.360 | 61.7 | 62.0 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 15.854 (14.410–17.297) | 0.951 (0.897–1.005) | 8.340 | 127.3 | 127.4 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 3.539 (3.463–3.616) | 0.046 (0.034–0.059) | 0.404 | 60.8 | 61.0 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 3.186 (3.140–3.232) | 0.042 (0.030–0.055) | 0.372 | 60.8 | 61.0 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 8.271 (8.119–8.422) | 0.194 (0.167–0.221) | 1.703 | 126.9 | 126.9 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.022 (0.019–0.025) | 0.004 (0.002–0.005) | 0.018 | 60.2 | 60.5 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.021 (0.018–0.024) | 0.004 (0.002–0.005) | 0.018 | 60.4 | 60.6 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.294 (0.238–0.351) | 0.061 (0.045–0.076) | 0.295 | 118.0 | 118.1 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 19.376 (19.146–19.605) | 0.828 (0.721–0.935) | 4.019 | 63.8 | 64.6 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 19.112 (19.071–19.153) | 0.280 (0.217–0.343) | 1.357 | 63.6 | 63.9 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 32.783 (32.134–33.432) | 1.890 (1.782–1.997) | 9.173 | 130.5 | 131.2 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 4.625 (4.529–4.721) | 0.177 (0.130–0.223) | 0.858 | 60.7 | 60.9 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 2.688 (2.680–2.696) | 0.222 (0.214–0.230) | 1.080 | 60.7 | 61.0 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 9.324 (9.199–9.449) | 0.362 (0.341–0.384) | 1.759 | 127.0 | 127.1 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.355 (0.335–0.375) | 0.023 (0.019–0.027) | 0.007 | 62.5 | 62.7 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.414 (0.393–0.436) | 0.022 (0.019–0.025) | 0.006 | 62.7 | 63.0 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.320 (1.259–1.381) | 0.145 (0.098–0.192) | 0.042 | 119.1 | 119.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 6.603 (6.573–6.633) | 0.185 (0.176–0.195) | 0.053 | 79.9 | 82.2 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 8.426 (8.246–8.607) | 0.238 (0.217–0.259) | 0.068 | 79.4 | 81.7 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 3.844 (3.168–4.521) | 0.156 (0.143–0.169) | 0.045 | 136.5 | 136.6 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 333.830 (331.904–335.757) | 31.727 (28.863–34.590) | 9.127 | 79.1 | 85.9 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 291.250 (291.064–291.436) | 5.890 (5.429–6.351) | 1.694 | 78.4 | 90.2 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 289.815 (287.166–292.464) | 7.216 (6.884–7.549) | 2.076 | 155.8 | 158.5 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 92.727 (91.174–94.281) | 0.751 (0.598–0.905) | 0.216 | 63.2 | 64.8 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 61.360 (56.841–65.879) | 0.533 (0.470–0.597) | 0.153 | 63.1 | 64.7 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 37.128 (36.467–37.789) | 2.265 (2.189–2.341) | 0.652 | 127.6 | 128.2 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 0.845 (0.836–0.853) | 0.041 (0.038–0.043) | 0.010 | 64.6 | 64.9 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 0.969 (0.933–1.006) | 0.040 (0.037–0.044) | 0.010 | 65.0 | 67.0 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 0.916 (0.916–0.916) | 0.072 (0.066–0.077) | 0.017 | 121.7 | 121.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 787.453 (762.883–812.022) | 35.767 (34.640–36.894) | 8.664 | 83.5 | 94.0 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 669.504 (668.643–670.365) | 10.294 (9.972–10.617) | 2.494 | 81.6 | 95.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 474.443 (449.968–498.918) | 21.797 (21.211–22.383) | 5.280 | 167.4 | 186.1 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 123.962 (123.788–124.137) | 1.229 (1.203–1.255) | 0.298 | 65.6 | 68.0 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 69.773 (69.342–70.205) | 1.269 (1.255–1.282) | 0.307 | 65.7 | 68.0 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 54.201 (54.026–54.377) | 5.328 (5.108–5.549) | 1.291 | 129.8 | 129.9 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 23.307 (22.916–23.699) | 0.382 (0.368–0.396) | 0.042 | 94.9 | 99.5 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 16.819 (16.305–17.333) | 0.288 (0.271–0.305) | 0.032 | 94.9 | 99.9 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 12.151 (12.150–12.152) | 0.205 (0.194–0.216) | 0.023 | 136.5 | 136.7 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 1,434.769 (1,407.585–1,461.953) | 31.793 (31.738–31.848) | 3.516 | 102.7 | 110.2 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 564.708 (549.015–580.401) | 14.749 (14.604–14.894) | 1.631 | 101.7 | 108.8 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 529.113 (523.619–534.606) | 22.629 (22.290–22.969) | 2.502 | 167.4 | 169.9 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 631.411 (610.149–652.673) | 1.962 (1.904–2.020) | 0.217 | 97.3 | 101.4 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 635.891 (620.613–651.169) | 2.727 (2.430–3.023) | 0.302 | 98.3 | 104.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 359.073 (356.383–361.762) | 12.541 (11.741–13.342) | 1.387 | 150.8 | 153.0 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 136.281 (130.765–141.798) | 1.157 (1.144–1.171) | 0.020 | 191.2 | 206.2 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 115.955 (114.749–117.161) | 1.054 (1.025–1.084) | 0.019 | 193.3 | 206.9 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 80.109 (78.139–82.079) | 0.872 (0.807–0.937) | 0.015 | 203.9 | 206.4 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 5,006.423 (4,977.059–5,035.788) | 171.583 (167.611–175.555) | 3.012 | 198.0 | 224.7 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 1,749.487 (1,742.311–1,756.663) | 90.340 (89.357–91.323) | 1.586 | 197.5 | 214.5 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 3,521.012 (2,840.334–4,201.690) | 103.617 (100.798–106.436) | 1.819 | 246.3 | 270.3 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 1,010.826 (1,006.672–1,014.980) | 13.482 (13.475–13.489) | 0.237 | 203.9 | 218.6 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 958.781 (950.426–967.136) | 13.343 (13.292–13.393) | 0.234 | 205.8 | 220.4 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 582.798 (579.524–586.071) | 22.481 (22.449–22.512) | 0.395 | 266.0 | 266.5 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 2,565.436 (2,518.033–2,612.839) | 7.713 (7.384–8.043) | 2.617 | 137.4 | 150.6 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 757.557 (753.545–761.570) | 1.727 (1.716–1.739) | 0.586 | 137.2 | 150.3 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 243.553 (235.251–251.854) | 0.640 (0.621–0.658) | 0.217 | 163.8 | 164.8 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 612.011 (610.743–613.280) | 15.138 (14.774–15.502) | 5.137 | 141.1 | 154.8 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 278.592 (273.819–283.365) | 7.990 (7.737–8.244) | 2.711 | 140.2 | 153.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 362.054 (343.147–380.960) | 9.618 (9.219–10.018) | 3.264 | 193.4 | 200.6 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 2,760.043 (2,713.119–2,806.967) | 6.887 (6.116–7.657) | 2.337 | 142.5 | 156.3 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 2,600.264 (2,537.955–2,662.574) | 5.095 (4.890–5.300) | 1.729 | 142.3 | 155.3 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 1,917.086 (1,847.941–1,986.231) | 9.667 (9.432–9.902) | 3.280 | 194.4 | 202.3 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 55,489.096 (52,051.429–58,926.764) | 60.171 (60.121–60.222) | 0.518 | 515.7 | 550.0 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 17,744.945 (17,550.617–17,939.272) | 23.377 (23.125–23.630) | 0.201 | 515.8 | 571.3 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 15,218.455 (13,741.826–16,695.084) | 12.851 (12.826–12.876) | 0.111 | 424.2 | 437.0 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 57,821.099 (51,995.720–63,646.477) | 13.700 (13.699–13.700) | 1.370 | 1577.1 | 1606.5 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 141.946 (140.875–143.017) | 3.576 (3.567–3.585) | 0.358 | 857.6 | 917.7 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 328.242 (323.965–332.519) | 5.466 (4.463–6.469) | 0.547 | 1291.4 | 1293.1 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 6.762 (6.741–6.783) | 20.168 (19.263–21.074) | 2.678 | 110.5 | 116.9 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 7.214 (7.159–7.269) | 7.872 (7.724–8.019) | 1.045 | 110.8 | 116.8 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 7.927 (7.761–8.092) | 4.619 (4.472–4.767) | 0.613 | 154.9 | 157.9 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 6.923 (6.896–6.949) | 16.737 (16.667–16.807) | 0.669 | 218.4 | 219.1 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 5.744 (5.697–5.791) | 14.206 (13.798–14.614) | 0.568 | 192.3 | 192.7 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 5.366 (5.103–5.630) | 11.485 (11.403–11.567) | 0.459 | 187.9 | 189.1 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 78.033 (77.773–78.292) | 0.110 (0.105–0.114) | 0.005 | 69.5 | 69.7 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 80.366 (80.297–80.435) | 0.107 (0.105–0.109) | 0.005 | 69.5 | 69.6 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 24.023 (24.017–24.028) | 0.096 (0.077–0.115) | 0.005 | 125.4 | 125.5 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 77.338 (77.327–77.348) | 1.003 (0.995–1.010) | 0.062 | 129.2 | 142.9 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 50.601 (49.938–51.265) | 0.846 (0.787–0.906) | 0.052 | 129.2 | 143.0 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 31.135 (31.011–31.260) | 0.422 (0.415–0.429) | 0.026 | 158.9 | 159.0 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 5.139 (5.113–5.165) | 0.033 (0.031–0.034) | 0.112 | 67.9 | 68.1 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 5.088 (5.083–5.093) | 0.036 (0.032–0.039) | 0.123 | 67.7 | 68.6 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 1.274 (1.236–1.313) | 0.050 (0.045–0.055) | 0.172 | 125.3 | 125.4 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 6.883 (6.701–7.065) | 6.347 (6.327–6.368) | 1.410 | 67.4 | 72.6 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 4.345 (4.328–4.361) | 3.782 (3.769–3.795) | 0.840 | 67.2 | 72.4 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 14.544 (14.463–14.624) | 4.280 (4.268–4.291) | 0.951 | 131.8 | 134.3 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.056 (0.053–0.059) | 0.006 (0.003–0.009) | 0.030 | 60.5 | 60.7 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.021 (0.018–0.024) | 0.005 (0.002–0.008) | 0.027 | 60.5 | 60.8 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.290 (0.239–0.340) | 0.043 (0.032–0.054) | 0.225 | 118.2 | 118.3 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.057 (0.051–0.064) | 0.004 (0.004–0.005) | 0.023 | 60.5 | 60.7 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.020 (0.018–0.022) | 0.004 (0.002–0.006) | 0.021 | 60.4 | 60.6 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.243 (0.223–0.264) | 0.043 (0.032–0.053) | 0.222 | 118.1 | 118.2 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.078 (0.061–0.096) | 0.030 (0.015–0.045) | 0.237 | 60.5 | 60.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.022 (0.019–0.026) | 0.004 (0.002–0.005) | 0.028 | 60.4 | 60.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.252 (0.223–0.280) | 0.041 (0.031–0.051) | 0.320 | 118.0 | 118.1 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.063 (0.055–0.070) | 0.005 (0.002–0.007) | 0.036 | 60.4 | 60.6 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.022 (0.019–0.024) | 0.004 (0.002–0.006) | 0.029 | 60.6 | 60.8 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.236 (0.213–0.259) | 0.041 (0.030–0.052) | 0.321 | 117.8 | 117.9 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.065 (0.059–0.071) | 0.004 (0.002–0.006) | 0.032 | 60.4 | 60.6 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.027 (0.021–0.032) | 0.004 (0.002–0.006) | 0.032 | 61.0 | 61.2 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.304 (0.261–0.347) | 0.049 (0.036–0.062) | 0.383 | 118.2 | 118.3 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 0.655 (0.631–0.678) | 2.584 (2.560–2.608) | 1.775 | 60.8 | 61.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 0.650 (0.618–0.682) | 2.579 (2.545–2.612) | 1.771 | 60.8 | 61.0 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 24.120 (23.891–24.348) | 3.638 (3.571–3.705) | 2.499 | 127.3 | 127.5 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 0.689 (0.664–0.714) | 2.552 (2.467–2.638) | 1.780 | 60.8 | 61.0 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 0.657 (0.623–0.692) | 2.588 (2.547–2.629) | 1.805 | 61.1 | 61.3 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 31.273 (30.377–32.169) | 4.615 (4.564–4.667) | 3.218 | 127.9 | 128.1 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 0.780 (0.757–0.803) | 2.992 (2.955–3.029) | 2.075 | 60.7 | 60.9 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 0.685 (0.648–0.722) | 2.832 (2.779–2.886) | 1.964 | 60.7 | 60.9 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 24.456 (24.166–24.747) | 3.665 (3.567–3.763) | 2.542 | 127.5 | 127.7 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 0.759 (0.734–0.783) | 16.820 (16.806–16.834) | 1.713 | 66.6 | 67.6 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 0.733 (0.700–0.766) | 16.158 (15.808–16.507) | 1.646 | 66.5 | 67.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 27.470 (27.373–27.567) | 16.991 (16.931–17.051) | 1.730 | 132.6 | 132.8 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 0.729 (0.689–0.770) | 17.137 (17.123–17.150) | 1.745 | 66.7 | 67.7 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 0.705 (0.679–0.731) | 17.512 (17.357–17.667) | 1.783 | 66.5 | 67.4 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 27.447 (27.384–27.510) | 16.437 (16.421–16.452) | 1.674 | 132.2 | 132.4 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 0.869 (0.841–0.897) | 20.368 (20.130–20.606) | 2.074 | 67.0 | 67.9 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 0.925 (0.899–0.951) | 17.412 (17.313–17.511) | 1.773 | 66.6 | 67.6 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 27.191 (27.084–27.297) | 16.557 (16.503–16.611) | 1.686 | 132.6 | 132.7 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 2.425 (2.424–2.426) | 0.007 (0.003–0.010) | 0.234 | 63.0 | 63.2 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 2.270 (2.213–2.328) | 0.008 (0.003–0.013) | 0.295 | 63.0 | 63.2 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 2.315 (2.214–2.416) | 0.096 (0.064–0.128) | 3.426 | 118.6 | 118.6 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 1.935 (1.926–1.945) | 0.005 (0.002–0.007) | 0.175 | 63.1 | 63.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 1.968 (1.919–2.017) | 0.005 (0.002–0.008) | 0.188 | 63.1 | 63.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 1.797 (1.794–1.799) | 0.052 (0.042–0.063) | 1.874 | 118.8 | 118.8 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 1.834 (1.831–1.836) | 0.006 (0.002–0.009) | 0.216 | 63.0 | 63.3 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 1.808 (1.788–1.828) | 0.006 (0.002–0.009) | 0.209 | 63.0 | 63.3 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 1.680 (1.644–1.716) | 0.066 (0.039–0.092) | 2.426 | 118.5 | 118.5 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 1.781 (1.746–1.815) | 0.005 (0.002–0.007) | 0.168 | 63.0 | 63.2 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 1.678 (1.672–1.683) | 0.004 (0.002–0.007) | 0.164 | 63.1 | 63.3 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 1.856 (1.804–1.908) | 0.051 (0.038–0.063) | 1.873 | 118.9 | 118.9 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 1.823 (1.812–1.834) | 0.006 (0.002–0.010) | 0.225 | 63.0 | 63.2 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 1.870 (1.831–1.910) | 0.006 (0.002–0.010) | 0.228 | 62.9 | 63.2 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 1.786 (1.753–1.818) | 0.063 (0.045–0.082) | 2.351 | 118.5 | 118.5 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 166.178 (166.026–166.331) | 41.012 (40.916–41.108) | 0.926 | 64.3 | 64.3 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 175.763 (173.746–177.779) | 43.044 (42.558–43.529) | 0.971 | 64.3 | 64.3 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 5,308.391 (4,600.092–6,016.690) | 2,306.515 (2,015.133–2,597.896) | 52.052 | 110.3 | 110.3 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 175.985 (173.906–178.065) | 40.524 (40.061–40.986) | 0.915 | 63.0 | 63.0 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 165.917 (162.402–169.433) | 38.825 (38.052–39.599) | 0.876 | 62.6 | 62.6 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 4,362.956 (4,286.541–4,439.371) | 1,902.093 (1,870.988–1,933.197) | 42.925 | 108.2 | 108.2 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 8.406 (8.188–8.624) | 0.290 (0.285–0.296) | 0.161 | 63.4 | 63.7 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 3.805 (3.797–3.813) | 0.149 (0.142–0.156) | 0.083 | 63.5 | 63.8 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 2.962 (2.811–3.114) | 0.148 (0.124–0.172) | 0.082 | 128.8 | 128.9 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 5.270 (5.232–5.307) | 0.275 (0.274–0.276) | 0.153 | 63.5 | 63.8 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 2.810 (2.704–2.915) | 0.174 (0.171–0.177) | 0.097 | 63.4 | 64.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 1.895 (1.843–1.948) | 0.112 (0.107–0.116) | 0.062 | 128.7 | 128.7 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 7.395 (7.267–7.522) | 0.278 (0.275–0.280) | 0.154 | 63.5 | 63.8 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 3.435 (3.411–3.458) | 0.153 (0.149–0.157) | 0.085 | 63.5 | 63.8 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 2.597 (2.524–2.670) | 0.135 (0.120–0.151) | 0.075 | 128.9 | 128.9 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 9,572.211 (8,816.490–10,327.932) | 40.156 (38.852–41.461) | 4.016 | 841.0 | 902.1 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 1,766.862 (1,765.819–1,767.906) | 9.857 (9.842–9.872) | 0.986 | 839.8 | 900.1 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 584.823 (571.333–598.312) | 2.706 (2.663–2.748) | 0.271 | 910.3 | 910.8 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 139.751 (137.620–141.882) | 0.670 (0.670–0.670) | 0.067 | 93.9 | 96.8 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 75.577 (74.636–76.518) | 0.427 (0.419–0.434) | 0.043 | 93.9 | 96.7 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 62.133 (61.872–62.394) | 0.326 (0.326–0.327) | 0.033 | 159.3 | 159.8 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 1,673.395 (1,545.623–1,801.167) | 2.397 (2.324–2.469) | 0.240 | 379.9 | 394.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 15.134 (14.234–16.035) | 0.979 (0.951–1.006) | 0.098 | 229.1 | 244.0 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 55.594 (50.831–60.358) | 1.640 (1.464–1.815) | 0.164 | 367.7 | 369.4 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 31.721 (30.770–32.673) | 0.289 (0.257–0.322) | 0.724 | 68.9 | 74.4 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 1.007 (0.983–1.031) | 0.137 (0.129–0.144) | 0.341 | 65.2 | 65.5 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 2.793 (2.650–2.937) | 0.235 (0.175–0.296) | 0.588 | 125.4 | 126.1 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 30.984 (30.938–31.030) | 0.268 (0.254–0.281) | 0.669 | 68.9 | 75.9 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 1.141 (1.038–1.244) | 0.162 (0.127–0.197) | 0.405 | 65.4 | 66.0 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 2.898 (2.573–3.222) | 0.164 (0.150–0.178) | 0.410 | 127.3 | 130.4 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 30.851 (30.523–31.179) | 0.245 (0.240–0.250) | 0.612 | 68.8 | 75.1 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 1.002 (0.930–1.074) | 0.120 (0.111–0.131) | 0.301 | 65.4 | 67.8 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 3.028 (2.775–3.282) | 0.159 (0.134–0.184) | 0.397 | 125.4 | 127.7 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 29.242 (29.183–29.301) | 0.233 (0.221–0.245) | 0.582 | 68.8 | 70.6 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 0.853 (0.829–0.877) | 0.119 (0.110–0.128) | 0.297 | 65.2 | 65.9 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 2.169 (1.999–2.340) | 0.238 (0.200–0.275) | 0.594 | 125.2 | 125.3 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 26.448 (26.432–26.465) | 0.217 (0.213–0.221) | 0.542 | 69.3 | 73.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.746 (0.727–0.764) | 0.103 (0.093–0.114) | 0.258 | 65.3 | 65.6 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 1.563 (1.553–1.573) | 0.100 (0.093–0.108) | 0.250 | 124.5 | 124.6 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 3,112.136 (3,080.819–3,143.453) | 15.259 (14.449–16.069) | 3.710 | 130.5 | 135.1 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 637.047 (612.701–661.392) | 6.032 (5.976–6.088) | 1.466 | 129.2 | 135.0 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 634.963 (627.018–642.909) | 6.306 (6.254–6.358) | 1.533 | 182.1 | 183.8 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 2,198.804 (2,168.680–2,228.928) | 23.225 (23.097–23.354) | 0.478 | 525.8 | 530.3 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 26.857 (26.400–27.315) | 9.920 (9.834–10.006) | 0.204 | 320.2 | 321.7 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 54.744 (53.790–55.699) | 7.116 (6.842–7.390) | 0.146 | 522.4 | 524.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 7.808 (7.746–7.870) | 88.073 (86.447–89.700) | 293.578 | 89.8 | 145.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 7.881 (7.849–7.913) | 98.578 (98.333–98.823) | 328.592 | 90.0 | 146.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 6.637 (6.472–6.803) | 91.745 (90.533–92.957) | 305.817 | 127.5 | 182.4 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 136.901 (135.203–138.598) | 1.288 (1.273–1.304) | 0.021 | 192.8 | 211.9 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 114.690 (114.245–115.136) | 1.162 (1.139–1.185) | 0.019 | 193.2 | 209.3 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 103.084 (100.939–105.228) | 0.865 (0.832–0.899) | 0.014 | 195.9 | 201.9 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 1,456.960 (1,436.693–1,477.227) | 2.498 (2.463–2.533) | 0.021 | 368.1 | 401.7 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 1,459.301 (1,393.187–1,525.415) | 2.495 (2.456–2.533) | 0.021 | 368.2 | 400.9 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 1,484.986 (1,137.264–1,832.709) | 2.609 (2.477–2.740) | 0.022 | 294.9 | 299.6 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 538.913 (522.124–555.702) | 6.958 (6.717–7.199) | 0.058 | 550.9 | 605.1 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 277.791 (267.265–288.317) | 4.789 (4.624–4.954) | 0.040 | 550.9 | 604.6 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 166.168 (162.348–169.989) | 2.829 (2.796–2.862) | 0.024 | 396.4 | 399.1 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 294.237 (293.896–294.578) | 6.928 (6.812–7.043) | 0.173 | 619.4 | 687.0 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 163.952 (159.187–168.718) | 5.113 (5.026–5.200) | 0.128 | 622.3 | 687.5 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 82.849 (82.318–83.379) | 2.581 (2.473–2.688) | 0.065 | 433.0 | 435.6 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 32.636 (32.348–32.925) | 0.260 (0.259–0.261) | 0.027 | 106.8 | 110.3 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 26.619 (25.564–27.674) | 0.277 (0.215–0.338) | 0.029 | 106.8 | 112.8 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 19.441 (19.427–19.456) | 0.203 (0.195–0.211) | 0.021 | 145.4 | 146.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 1,659.750 (1,631.535–1,687.965) | 0.972 (0.958–0.985) | 0.021 | 326.8 | 336.3 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 57.999 (57.059–58.939) | 1.234 (1.089–1.379) | 0.026 | 283.3 | 292.7 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 1,628.856 (994.767–2,262.945) | 0.905 (0.773–1.036) | 0.019 | 320.2 | 320.5 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 2.052 (2.044–2.061) | 0.543 (0.514–0.572) | 0.005 | 78.2 | 84.4 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 2.517 (2.398–2.637) | 0.527 (0.510–0.543) | 0.005 | 78.6 | 84.0 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 4.763 (4.729–4.798) | 0.529 (0.506–0.552) | 0.005 | 134.1 | 134.6 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 176.828 (172.675–180.980) | 4.812 (4.797–4.827) | 0.158 | 146.5 | 147.1 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 5.082 (4.597–5.566) | 2.647 (2.637–2.657) | 0.087 | 113.7 | 114.1 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 7.238 (6.687–7.789) | 1.745 (1.487–2.003) | 0.057 | 170.8 | 177.5 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 34,555.588 (33,080.564–36,030.613) | 9.480 (9.249–9.710) | 0.013 | 434.4 | 421.9 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 39.704 (38.758–40.651) | 7.500 (7.415–7.584) | 0.011 | 329.3 | 340.3 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 34,883.425 (34,168.708–35,598.142) | 2.853 (2.816–2.889) | 0.004 | 405.9 | 353.5 |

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
