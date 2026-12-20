# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `0403547d5b772e81ac3c0ea5f0fc847f0280a9fb` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

## How often did new Rust win?

Counts are **better / tied / worse** for new Rust. Each case counts once, including separate folds and seeds. Quality compares the primary score at six decimal places in the direction shown below. Costs use unrounded values.

| Cases | Measure | vs. scikit-learn | vs. old Rust |
|---|---|---:|---:|
| All (71) | Quality | 14 / 44 / 13 | 0 / 70 / 1 |
| All (71) | Response | 42 / 0 / 29 | 47 / 0 / 24 |
| All (71) | Fit | 41 / 0 / 30 | 52 / 0 / 19 |
| All (71) | Peak worker RSS | 64 / 0 / 7 | 46 / 1 / 24 |
| Without Taxi (70) | Quality | 14 / 43 / 13 | 0 / 69 / 1 |
| Without Taxi (70) | Response | 42 / 0 / 28 | 46 / 0 / 24 |
| Without Taxi (70) | Fit | 40 / 0 / 30 | 51 / 0 / 19 |
| Without Taxi (70) | Peak worker RSS | 63 / 0 / 7 | 45 / 1 / 24 |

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
| Response (ms) | beir · TfidfTransformer | 107.816 | 91.558 | 16.258 |
| Response (ms) | mnist · KMeans pixels | 19.021 | 4.455 | 14.566 |
| Response (ms) | bike · ExtraTreesRegressor (32 trees) | 19.725 | 11.673 | 8.052 |
| Response (ms) | shuttle · IsolationForest (64 trees) seed42 | 23.287 | 17.681 | 5.606 |
| Response (ms) | taxi · Ridge | 7.033 | 2.400 | 4.633 |
| Fit (ms) | cover · LogisticRegression | 21,244.921 | 16,618.063 | 4,626.858 |
| Fit (ms) | mnist · KMeans pixels | 2,849.865 | 747.880 | 2,101.985 |
| Fit (ms) | bank · HistGradientBoostingClassifier | 2,845.245 | 1,409.940 | 1,435.305 |
| Fit (ms) | ieee · LogisticRegression | 1,965.669 | 635.314 | 1,330.355 |
| Fit (ms) | har · LogisticRegression | 1,853.777 | 527.239 | 1,326.538 |
| Peak worker RSS (MiB) | santander · LogisticRegression | 680.578 | 434.656 | 245.922 |
| Peak worker RSS (MiB) | porto · LogisticRegression | 604.281 | 398.344 | 205.938 |
| Peak worker RSS (MiB) | cover · LogisticRegression | 570.750 | 436.172 | 134.578 |
| Peak worker RSS (MiB) | ieee · LogisticRegression | 401.656 | 296.906 | 104.750 |
| Peak worker RSS (MiB) | credit · LogisticRegression | 217.547 | 206.016 | 11.531 |

## All datasets

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.785 / 0.552 / 6.176 | 0.030 / 0.021 / 2.285 | 61.5 / 61.5 / 118.9 | 1.42× / 1.42× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 8.351 / 11.370 / 20.320 | 0.465 / 0.245 / 1.556 | 62.4 / 62.4 / 128.1 | 0.73× / 1.90× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 8.868 / 14.282 / 29.176 | 0.216 / 0.242 / 0.907 | 61.9 / 61.9 / 127.4 | 0.62× / 0.89× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.122 / 0.044 / 0.719 | 0.363 / 0.012 / 0.167 | 61.5 / 61.2 / 118.6 | 2.79× / 29.65× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 51.257 / 57.564 / 53.451 | 3.352 / 2.194 / 3.246 | 65.2 / 64.7 / 131.8 | 0.89× / 1.53× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 8.149 / 6.456 / 24.187 | 0.448 / 0.398 / 0.668 | 62.0 / 61.4 / 127.5 | 1.26× / 1.12× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.664 / 0.680 / 1.781 | 0.079 / 0.035 / 0.172 | 63.5 / 63.1 / 120.1 | 0.98× / 2.25× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 8.315 / 8.417 / 5.316 | 0.172 / 0.201 / 0.323 | 81.7 / 82.0 / 136.5 | 0.99× / 0.86× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 409.017 / 567.465 / 441.065 | 63.162 / 19.725 / 11.673 | 94.5 / 83.5 / 161.8 | 0.72× / 3.20× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 111.748 / 91.325 / 53.999 | 0.673 / 0.794 / 2.587 | 64.8 / 64.6 / 128.5 | 1.22× / 0.85× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 3.749 / 1.203 / 1.477 | 0.049 / 0.054 / 0.185 | 66.9 / 67.0 / 122.3 | 3.12× / 0.90× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 1,790.606 / 1,018.074 / 759.205 | 47.583 / 24.447 / 31.614 | 93.8 / 94.1 / 172.8 | 1.76× / 1.95× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 171.322 / 118.833 / 71.708 | 1.825 / 1.820 / 7.077 | 68.4 / 68.4 / 129.9 | 1.44× / 1.00× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 78.617 / 26.361 / 17.473 | 2.771 / 0.514 / 0.370 | 98.8 / 99.2 / 138.0 | 2.98× / 5.40× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 4,139.048 / 893.301 / 894.663 | 121.654 / 27.153 / 48.721 | 109.9 / 107.1 / 177.1 | 4.63× / 4.48× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 2,935.620 / 2,845.245 / 1,409.940 | 5.315 / 5.452 / 60.928 | 103.0 / 102.7 / 152.8 | 1.03× / 0.97× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 264.560 / 197.536 / 482.167 | 3.337 / 2.258 / 3.616 | 211.7 / 210.1 / 206.2 | 1.34× / 1.48× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 11,964.106 / 2,985.793 / 17,803.159 | 354.936 / 134.598 / 182.242 | 223.8 / 219.3 / 267.0 | 4.01× / 2.64× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 3,996.025 / 2,362.870 / 1,262.532 | 31.402 / 27.814 / 43.287 | 227.8 / 233.8 / 284.8 | 1.69× / 1.13× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 5,440.874 / 1,853.777 / 527.239 | 13.059 / 4.048 / 1.544 | 150.8 / 150.8 / 167.2 | 2.94× / 3.23× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 1,427.949 / 504.780 / 587.603 | 32.014 / 16.329 / 15.619 | 155.5 / 154.2 / 200.8 | 2.83× / 1.96× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 8,494.266 / 8,074.373 / 7,571.971 | 17.586 / 26.284 / 63.839 | 157.0 / 157.1 / 201.0 | 1.05× / 0.67× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 68,328.272 / 21,244.921 / 16,618.063 | 85.291 / 17.742 / 15.831 | 548.6 / 570.8 / 436.2 | 3.22× / 4.81× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 45,439.393 / 388.059 / 233.501 | 10.865 / 6.890 / 3.359 | 1640.9 / 919.6 / 1293.0 | 117.09× / 1.58× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 4.637 / 4.830 / 7.751 | 14.231 / 5.738 / 4.498 | 116.8 / 116.8 / 157.8 | 0.96× / 2.48× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 6.624 / 5.889 / 4.588 | 16.007 / 14.058 / 9.912 | 218.9 / 193.2 / 188.5 | 1.12× / 1.14× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 78.168 / 80.237 / 21.958 | 0.108 / 0.109 / 0.075 | 72.5 / 69.6 / 125.6 | 0.97× / 0.99× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 71.805 / 49.662 / 42.979 | 0.943 / 0.749 / 0.660 | 142.8 / 142.9 / 159.5 | 1.45× / 1.26× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 7.690 / 17.388 / 3.878 | 0.059 / 0.069 / 0.168 | 68.2 / 71.0 / 127.6 | 0.44× / 0.86× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 12.171 / 7.037 / 31.425 | 11.462 / 6.587 / 9.044 | 73.0 / 72.4 / 135.5 | 1.73× / 1.74× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.104 / 0.057 / 0.449 | 0.008 / 0.009 / 0.067 | 61.5 / 61.9 / 118.9 | 1.91× / 0.83× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 0.655 / 0.661 / 24.835 | 2.423 / 2.465 / 3.739 | 61.1 / 61.1 / 128.2 | 0.88× / 0.98× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 0.755 / 0.754 / 27.430 | 16.739 / 18.118 / 17.117 | 67.9 / 67.9 / 132.8 | 1.05× / 1.00× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 2.091 / 2.214 / 2.199 | 0.006 / 0.008 / 0.086 | 64.1 / 66.3 / 119.6 | 1.02× / 0.72× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 295.196 / 306.677 / 4,404.333 | 71.335 / 73.119 / 1,906.489 | 65.2 / 64.8 / 111.1 | 0.96× / 0.98× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 257.146 / 261.478 / 4,827.850 | 58.883 / 59.856 / 2,097.212 | 63.1 / 62.7 / 109.0 | 0.98× / 0.98× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 7.007 / 4.908 / 2.286 | 0.276 / 0.222 / 0.116 | 63.8 / 63.6 / 128.9 | 1.41× / 1.26× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 10,835.613 / 2,849.865 / 747.880 | 39.854 / 19.021 / 4.455 | 901.5 / 900.5 / 911.3 | 3.80× / 2.10× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 151.350 / 133.306 / 62.463 | 0.697 / 0.757 / 0.372 | 96.7 / 96.6 / 159.9 | 1.14× / 0.92× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 1,706.412 / 14.187 / 36.247 | 2.223 / 0.956 / 1.164 | 395.1 / 244.8 / 367.7 | 120.28× / 2.32× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 28.203 / 0.872 / 2.863 | 0.276 / 0.131 / 0.177 | 75.2 / 66.3 / 131.8 | 32.35× / 1.72× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 4,058.877 / 630.566 / 440.834 | 18.052 / 6.365 / 5.438 | 137.4 / 134.8 / 183.4 | 6.44× / 2.84× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 2,563.676 / 27.006 / 80.954 | 31.282 / 10.232 / 9.264 | 530.7 / 323.5 / 526.8 | 94.93× / 3.06× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 9.878 / 8.673 / 6.782 | 119.223 / 107.816 / 91.558 | 146.6 / 146.0 / 183.2 | 1.14× / 1.11× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 118.447 / 136.317 / 100.843 | 1.071 / 1.217 / 1.001 | 209.1 / 217.5 / 206.0 | 0.87× / 0.88× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 1,517.032 / 1,965.669 / 635.314 | 2.865 / 4.505 / 1.242 | 401.3 / 401.7 / 296.9 | 0.77× / 0.64× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 342.349 / 177.932 / 124.052 | 4.037 / 3.338 / 1.784 | 604.2 / 604.3 / 398.3 | 1.92× / 1.21× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 242.181 / 101.533 / 79.118 | 5.361 / 3.406 / 2.476 | 684.4 / 680.6 / 434.7 | 2.39× / 1.57× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 24.661 / 18.559 / 13.785 | 0.201 / 0.161 / 0.199 | 109.1 / 109.1 / 142.5 | 1.33× / 1.25× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 1,670.305 / 39.368 / 615.804 | 0.991 / 0.633 / 0.225 | 336.0 / 292.0 / 321.0 | 42.43× / 1.57× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 1.760 / 1.917 / 3.356 | 0.511 / 0.421 / 0.358 | 83.4 / 83.9 / 134.1 | 0.92× / 1.22× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 175.186 / 7.060 / 9.972 | 5.324 / 2.770 / 4.593 | 146.9 / 114.3 / 177.4 | 24.82× / 1.92× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 47,296.502 / 36.598 / 37,866.776 | 45.364 / 7.033 / 2.400 | 434.5 / 340.5 / 404.4 | 1292.34× / 6.45× |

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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 594.2 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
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
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.785 (0.627–0.943) | 0.030 (0.011–0.049) | 0.261 | 61.2 | 61.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.552 (0.453–0.652) | 0.021 (0.009–0.033) | 0.184 | 61.1 | 61.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 6.176 (5.843–6.508) | 2.285 (0.505–4.065) | 20.042 | 118.9 | 118.9 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 8.351 (7.976–8.727) | 0.465 (0.452–0.479) | 4.082 | 62.0 | 62.4 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 11.370 (6.613–16.126) | 0.245 (0.168–0.322) | 2.151 | 62.1 | 62.4 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 20.320 (20.014–20.625) | 1.556 (1.518–1.594) | 13.649 | 128.0 | 128.1 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 8.868 (8.798–8.937) | 0.216 (0.158–0.273) | 1.891 | 61.7 | 61.9 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 14.282 (10.576–17.988) | 0.242 (0.141–0.343) | 2.120 | 61.6 | 61.9 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 29.176 (27.592–30.759) | 0.907 (0.726–1.087) | 7.953 | 127.4 | 127.4 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.122 (0.110–0.133) | 0.363 (0.240–0.485) | 1.760 | 61.3 | 61.5 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.044 (0.036–0.052) | 0.012 (0.004–0.020) | 0.059 | 61.0 | 61.2 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.719 (0.553–0.884) | 0.167 (0.084–0.250) | 0.809 | 118.6 | 118.6 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 51.257 (50.480–52.035) | 3.352 (3.214–3.490) | 16.271 | 64.1 | 65.2 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 57.564 (56.886–58.242) | 2.194 (0.743–3.645) | 10.649 | 63.9 | 64.7 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 53.451 (50.575–56.328) | 3.246 (2.863–3.629) | 15.756 | 130.4 | 131.8 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 8.149 (7.953–8.345) | 0.448 (0.417–0.478) | 2.173 | 61.7 | 62.0 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 6.456 (6.247–6.664) | 0.398 (0.355–0.442) | 1.932 | 61.2 | 61.4 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 24.187 (22.730–25.643) | 0.668 (0.619–0.717) | 3.244 | 127.5 | 127.5 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.664 (0.650–0.678) | 0.079 (0.035–0.123) | 0.023 | 62.9 | 63.5 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.680 (0.619–0.742) | 0.035 (0.031–0.039) | 0.010 | 62.8 | 63.1 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.781 (1.664–1.897) | 0.172 (0.112–0.232) | 0.050 | 119.9 | 120.1 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 8.315 (8.160–8.470) | 0.172 (0.166–0.179) | 0.050 | 79.9 | 81.7 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 8.417 (8.238–8.595) | 0.201 (0.183–0.218) | 0.058 | 79.5 | 82.0 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 5.316 (4.543–6.090) | 0.323 (0.287–0.359) | 0.093 | 136.4 | 136.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 409.017 (379.099–438.936) | 63.162 (52.117–74.207) | 18.171 | 79.8 | 94.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 567.465 (545.516–589.414) | 19.725 (12.763–26.686) | 5.675 | 78.7 | 83.5 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 441.065 (408.596–473.534) | 11.673 (9.816–13.531) | 3.358 | 156.9 | 161.8 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 111.748 (111.389–112.106) | 0.673 (0.576–0.770) | 0.194 | 63.5 | 64.8 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 91.325 (86.160–96.489) | 0.794 (0.717–0.872) | 0.229 | 63.4 | 64.6 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 53.999 (43.631–64.368) | 2.587 (2.506–2.667) | 0.744 | 128.2 | 128.5 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 3.749 (3.471–4.028) | 0.049 (0.047–0.051) | 0.012 | 64.8 | 66.9 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 1.203 (1.027–1.380) | 0.054 (0.051–0.058) | 0.013 | 64.8 | 67.0 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.477 (1.265–1.688) | 0.185 (0.118–0.253) | 0.045 | 122.2 | 122.3 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 1,790.606 (1,344.691–2,236.520) | 47.583 (46.493–48.674) | 11.527 | 83.0 | 93.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 1,018.074 (1,000.142–1,036.007) | 24.447 (20.085–28.809) | 5.922 | 82.5 | 94.1 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 759.205 (726.694–791.716) | 31.614 (29.832–33.397) | 7.658 | 166.6 | 172.8 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 171.322 (163.310–179.333) | 1.825 (1.788–1.862) | 0.442 | 65.6 | 68.4 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 118.833 (118.529–119.136) | 1.820 (1.814–1.826) | 0.441 | 65.8 | 68.4 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 71.708 (70.295–73.122) | 7.077 (6.957–7.197) | 1.714 | 129.3 | 129.9 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 78.617 (75.573–81.662) | 2.771 (2.616–2.926) | 0.306 | 94.5 | 98.8 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 26.361 (24.665–28.057) | 0.514 (0.405–0.622) | 0.057 | 94.1 | 99.2 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 17.473 (16.546–18.400) | 0.370 (0.324–0.416) | 0.041 | 137.9 | 138.0 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 4,139.048 (3,720.956–4,557.140) | 121.654 (96.090–147.218) | 13.453 | 104.3 | 109.9 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 893.301 (836.234–950.369) | 27.153 (26.118–28.188) | 3.003 | 102.0 | 107.1 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 894.663 (886.146–903.181) | 48.721 (44.169–53.273) | 5.388 | 168.7 | 177.1 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 2,935.620 (2,125.445–3,745.795) | 5.315 (4.967–5.664) | 0.588 | 97.8 | 103.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 2,845.245 (2,215.271–3,475.220) | 5.452 (4.494–6.410) | 0.603 | 97.8 | 102.7 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 1,409.940 (982.128–1,837.753) | 60.928 (50.301–71.555) | 6.738 | 150.3 | 152.8 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 264.560 (250.230–278.890) | 3.337 (3.318–3.357) | 0.059 | 190.9 | 211.7 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 197.536 (187.865–207.207) | 2.258 (2.199–2.317) | 0.040 | 192.8 | 210.1 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 482.167 (339.781–624.553) | 3.616 (3.586–3.645) | 0.063 | 200.0 | 206.2 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 11,964.106 (11,882.347–12,045.864) | 354.936 (350.540–359.333) | 6.231 | 202.3 | 223.8 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 2,985.793 (2,734.861–3,236.724) | 134.598 (130.661–138.534) | 2.363 | 195.8 | 219.3 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 17,803.159 (13,763.364–21,842.953) | 182.242 (166.644–197.840) | 3.199 | 267.0 | 235.0 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 3,996.025 (2,617.490–5,374.561) | 31.402 (31.168–31.636) | 0.551 | 205.8 | 227.8 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 2,362.870 (2,312.448–2,413.292) | 27.814 (26.790–28.839) | 0.488 | 208.1 | 233.8 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 1,262.532 (1,242.854–1,282.209) | 43.287 (42.260–44.314) | 0.760 | 271.2 | 284.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 5,440.874 (4,926.686–5,955.062) | 13.059 (12.756–13.362) | 4.431 | 137.8 | 150.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 1,853.777 (1,841.538–1,866.016) | 4.048 (3.986–4.110) | 1.374 | 137.7 | 150.8 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 527.239 (519.189–535.288) | 1.544 (1.445–1.642) | 0.524 | 166.1 | 167.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 1,427.949 (1,356.113–1,499.784) | 32.014 (29.144–34.883) | 10.863 | 141.1 | 155.5 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 504.780 (499.717–509.843) | 16.329 (15.684–16.973) | 5.541 | 140.1 | 154.2 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 587.603 (558.808–616.399) | 15.619 (15.543–15.696) | 5.300 | 193.3 | 200.8 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 8,494.266 (7,433.747–9,554.785) | 17.586 (16.454–18.717) | 5.967 | 143.0 | 157.0 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 8,074.373 (7,242.285–8,906.461) | 26.284 (18.803–33.764) | 8.919 | 143.4 | 157.1 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 7,571.971 (6,018.997–9,124.945) | 63.839 (63.604–64.073) | 21.662 | 201.0 | 165.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 68,328.272 (60,141.920–76,514.623) | 85.291 (73.184–97.399) | 0.734 | 515.1 | 548.6 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 21,244.921 (19,327.458–23,162.385) | 17.742 (17.609–17.875) | 0.153 | 515.5 | 570.8 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 16,618.063 (15,251.640–17,984.487) | 15.831 (15.741–15.920) | 0.136 | 423.7 | 436.2 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 45,439.393 (40,012.554–50,866.231) | 10.865 (10.667–11.062) | 1.086 | 1579.4 | 1640.9 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 388.059 (384.996–391.121) | 6.890 (6.755–7.026) | 0.689 | 857.2 | 919.6 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 233.501 (231.601–235.401) | 3.359 (3.346–3.373) | 0.336 | 1292.9 | 1293.0 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 4.637 (4.538–4.737) | 14.231 (13.976–14.486) | 1.889 | 110.8 | 116.8 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 4.830 (4.790–4.870) | 5.738 (5.412–6.063) | 0.762 | 110.7 | 116.8 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 7.751 (7.693–7.808) | 4.498 (4.392–4.603) | 0.597 | 154.8 | 157.8 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 6.624 (6.608–6.639) | 16.007 (15.929–16.086) | 0.640 | 218.2 | 218.9 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 5.889 (5.803–5.974) | 14.058 (14.034–14.082) | 0.562 | 192.4 | 193.2 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 4.588 (4.513–4.663) | 9.912 (9.815–10.009) | 0.396 | 188.1 | 188.5 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 78.168 (78.142–78.194) | 0.108 (0.105–0.110) | 0.005 | 70.4 | 72.5 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 80.237 (78.490–81.984) | 0.109 (0.108–0.110) | 0.005 | 69.4 | 69.6 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 21.958 (21.883–22.034) | 0.075 (0.061–0.089) | 0.004 | 125.3 | 125.6 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 71.805 (71.530–72.081) | 0.943 (0.928–0.957) | 0.058 | 129.2 | 142.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 49.662 (49.294–50.031) | 0.749 (0.749–0.749) | 0.046 | 129.2 | 142.9 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 42.979 (42.482–43.476) | 0.660 (0.592–0.728) | 0.041 | 159.4 | 159.5 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 7.690 (7.668–7.711) | 0.059 (0.046–0.072) | 0.202 | 68.0 | 68.2 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 17.388 (17.006–17.771) | 0.069 (0.058–0.079) | 0.236 | 68.5 | 71.0 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 3.878 (3.628–4.128) | 0.168 (0.153–0.182) | 0.574 | 126.7 | 127.6 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 12.171 (11.938–12.404) | 11.462 (10.173–12.751) | 2.547 | 67.5 | 73.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 7.037 (6.736–7.339) | 6.587 (6.440–6.733) | 1.464 | 67.2 | 72.4 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 31.425 (29.232–33.618) | 9.044 (8.847–9.242) | 2.010 | 132.8 | 135.5 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.149 (0.093–0.204) | 0.017 (0.006–0.028) | 0.088 | 61.2 | 61.5 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.058 (0.037–0.078) | 0.010 (0.005–0.014) | 0.050 | 61.2 | 61.4 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.758 (0.591–0.924) | 0.110 (0.081–0.139) | 0.575 | 118.8 | 118.9 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.084 (0.079–0.089) | 0.005 (0.003–0.007) | 0.028 | 61.3 | 61.5 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.047 (0.037–0.057) | 0.009 (0.005–0.012) | 0.046 | 61.5 | 61.7 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.449 (0.372–0.527) | 0.060 (0.050–0.070) | 0.312 | 118.8 | 118.8 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.111 (0.095–0.127) | 0.008 (0.003–0.012) | 0.061 | 61.3 | 61.5 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.058 (0.040–0.076) | 0.009 (0.004–0.015) | 0.074 | 61.4 | 61.6 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.457 (0.372–0.542) | 0.067 (0.051–0.084) | 0.525 | 118.4 | 118.5 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.104 (0.097–0.111) | 0.009 (0.004–0.015) | 0.071 | 61.1 | 61.3 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.057 (0.038–0.077) | 0.005 (0.003–0.007) | 0.042 | 61.6 | 61.9 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.389 (0.346–0.431) | 0.116 (0.075–0.156) | 0.904 | 118.4 | 118.5 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.079 (0.075–0.083) | 0.005 (0.003–0.008) | 0.042 | 60.6 | 60.8 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.033 (0.029–0.036) | 0.008 (0.003–0.012) | 0.060 | 60.5 | 60.7 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.406 (0.354–0.458) | 0.052 (0.046–0.058) | 0.407 | 118.0 | 118.1 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 0.709 (0.683–0.735) | 3.027 (2.990–3.064) | 2.079 | 60.8 | 61.0 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 0.855 (0.811–0.900) | 3.416 (3.382–3.449) | 2.346 | 60.8 | 61.0 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 25.322 (25.170–25.473) | 3.739 (3.686–3.791) | 2.568 | 127.5 | 127.7 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 0.655 (0.634–0.677) | 2.421 (2.393–2.449) | 1.688 | 60.9 | 61.1 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 0.568 (0.533–0.604) | 2.418 (2.397–2.438) | 1.686 | 60.8 | 61.0 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 24.352 (24.217–24.486) | 3.694 (3.627–3.762) | 2.576 | 127.9 | 128.2 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 0.583 (0.553–0.612) | 2.423 (2.394–2.452) | 1.681 | 60.7 | 60.9 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 0.661 (0.649–0.673) | 2.465 (2.433–2.497) | 1.709 | 61.0 | 61.1 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 24.835 (24.722–24.947) | 3.901 (3.829–3.973) | 2.705 | 127.3 | 127.6 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 1.062 (1.022–1.103) | 23.887 (23.205–24.569) | 2.433 | 66.9 | 67.9 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 0.993 (0.953–1.033) | 23.287 (23.127–23.447) | 2.372 | 66.5 | 67.5 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 28.857 (28.778–28.937) | 17.681 (17.613–17.749) | 1.801 | 132.6 | 132.8 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 0.713 (0.683–0.744) | 16.503 (16.450–16.556) | 1.681 | 66.6 | 67.5 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 0.754 (0.722–0.785) | 16.461 (16.300–16.623) | 1.676 | 66.7 | 67.6 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 25.920 (25.886–25.955) | 15.463 (15.447–15.479) | 1.575 | 132.2 | 132.4 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 0.755 (0.725–0.786) | 16.739 (16.658–16.821) | 1.705 | 66.5 | 67.5 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 0.721 (0.689–0.753) | 18.118 (18.088–18.148) | 1.845 | 66.9 | 67.9 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 27.430 (27.396–27.464) | 17.117 (16.819–17.416) | 1.743 | 132.4 | 132.5 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 1.719 (1.718–1.719) | 0.003 (0.002–0.004) | 0.110 | 62.9 | 63.1 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 1.668 (1.650–1.685) | 0.004 (0.002–0.006) | 0.135 | 62.9 | 63.2 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 1.723 (1.676–1.770) | 0.053 (0.041–0.065) | 1.886 | 118.8 | 118.8 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 1.736 (1.727–1.744) | 0.004 (0.002–0.005) | 0.127 | 62.8 | 63.0 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 1.701 (1.683–1.718) | 0.004 (0.002–0.007) | 0.153 | 63.0 | 63.3 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 1.854 (1.764–1.943) | 0.056 (0.042–0.070) | 2.009 | 118.6 | 118.7 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 2.091 (2.061–2.122) | 0.006 (0.003–0.009) | 0.214 | 63.0 | 63.2 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 2.214 (2.197–2.232) | 0.008 (0.003–0.013) | 0.296 | 63.0 | 63.2 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 2.199 (2.068–2.330) | 0.090 (0.059–0.121) | 3.329 | 118.8 | 118.8 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 2.468 (2.341–2.595) | 0.009 (0.003–0.014) | 0.323 | 63.5 | 63.7 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 2.667 (2.536–2.799) | 0.014 (0.003–0.025) | 0.520 | 63.7 | 63.9 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 3.148 (3.123–3.174) | 0.086 (0.062–0.110) | 3.170 | 119.5 | 119.6 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 4.898 (4.644–5.153) | 0.007 (0.004–0.011) | 0.269 | 63.2 | 64.1 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 4.006 (3.802–4.210) | 0.011 (0.007–0.015) | 0.397 | 63.7 | 66.3 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 5.026 (4.660–5.392) | 0.137 (0.089–0.185) | 5.079 | 119.3 | 119.3 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 295.196 (294.232–296.160) | 71.335 (71.263–71.407) | 1.610 | 65.2 | 65.2 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 306.677 (302.388–310.966) | 73.119 (72.420–73.819) | 1.650 | 64.8 | 64.8 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 4,404.333 (4,383.445–4,425.221) | 1,906.489 (1,903.734–1,909.243) | 43.024 | 111.1 | 111.1 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 257.146 (251.713–262.580) | 58.883 (57.810–59.956) | 1.329 | 63.1 | 63.1 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 261.478 (249.205–273.751) | 59.856 (57.041–62.670) | 1.351 | 62.7 | 62.7 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 4,827.850 (4,604.360–5,051.340) | 2,097.212 (2,004.613–2,189.810) | 47.328 | 109.0 | 109.0 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 7.902 (7.893–7.911) | 0.276 (0.269–0.283) | 0.153 | 63.4 | 63.6 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 5.608 (5.577–5.639) | 0.222 (0.219–0.224) | 0.123 | 63.4 | 63.6 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 2.580 (2.554–2.607) | 0.124 (0.115–0.134) | 0.069 | 128.7 | 128.8 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 5.176 (5.167–5.186) | 0.281 (0.276–0.287) | 0.156 | 63.5 | 63.8 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 3.734 (3.733–3.734) | 0.224 (0.219–0.228) | 0.125 | 63.2 | 63.5 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 1.841 (1.816–1.867) | 0.116 (0.106–0.126) | 0.064 | 128.9 | 128.9 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 7.007 (6.964–7.050) | 0.270 (0.255–0.285) | 0.150 | 63.5 | 63.8 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 4.908 (4.899–4.918) | 0.210 (0.208–0.211) | 0.117 | 63.3 | 63.5 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 2.286 (2.237–2.335) | 0.108 (0.103–0.113) | 0.060 | 128.8 | 128.9 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 10,835.613 (10,610.051–11,061.174) | 39.854 (39.824–39.883) | 3.985 | 840.4 | 901.5 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 2,849.865 (2,844.930–2,854.800) | 19.021 (18.486–19.557) | 1.902 | 840.5 | 900.5 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 747.880 (740.115–755.645) | 4.455 (4.150–4.760) | 0.446 | 911.2 | 911.3 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 151.350 (148.948–153.752) | 0.697 (0.695–0.700) | 0.070 | 93.9 | 96.7 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 133.306 (131.362–135.249) | 0.757 (0.750–0.764) | 0.076 | 93.8 | 96.6 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 62.463 (61.370–63.557) | 0.372 (0.341–0.403) | 0.037 | 159.3 | 159.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 1,706.412 (1,700.650–1,712.175) | 2.223 (2.161–2.284) | 0.222 | 380.0 | 395.1 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 14.187 (14.081–14.294) | 0.956 (0.924–0.988) | 0.096 | 229.4 | 244.8 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 36.247 (35.403–37.090) | 1.164 (1.086–1.242) | 0.116 | 366.0 | 367.7 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 34.614 (33.562–35.667) | 0.290 (0.267–0.313) | 0.725 | 68.8 | 75.2 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 1.116 (1.103–1.129) | 0.170 (0.136–0.203) | 0.424 | 65.2 | 65.6 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 3.475 (3.295–3.655) | 0.288 (0.256–0.321) | 0.721 | 125.5 | 128.2 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 27.448 (27.398–27.497) | 0.276 (0.222–0.329) | 0.689 | 69.1 | 69.4 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 0.906 (0.848–0.965) | 0.116 (0.110–0.123) | 0.291 | 65.3 | 65.7 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 2.946 (2.575–3.317) | 0.177 (0.159–0.194) | 0.441 | 125.0 | 130.0 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 28.203 (27.747–28.659) | 0.280 (0.265–0.295) | 0.700 | 68.9 | 69.8 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 0.872 (0.843–0.900) | 0.118 (0.110–0.126) | 0.295 | 65.3 | 65.7 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 2.625 (2.333–2.916) | 0.316 (0.176–0.455) | 0.789 | 124.8 | 130.4 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 29.079 (29.062–29.096) | 0.229 (0.223–0.235) | 0.572 | 69.5 | 69.8 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 0.855 (0.829–0.880) | 0.141 (0.109–0.173) | 0.353 | 65.5 | 66.0 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 1.931 (1.827–2.035) | 0.126 (0.116–0.135) | 0.314 | 124.7 | 124.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 25.307 (24.647–25.968) | 0.226 (0.218–0.234) | 0.565 | 69.2 | 69.5 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 0.763 (0.744–0.782) | 0.131 (0.106–0.156) | 0.328 | 65.6 | 66.3 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 2.863 (2.609–3.117) | 0.157 (0.143–0.172) | 0.393 | 124.8 | 131.8 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 4,058.877 (3,733.839–4,383.916) | 18.052 (17.599–18.504) | 4.389 | 131.0 | 137.4 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 630.566 (624.907–636.224) | 6.365 (6.268–6.463) | 1.548 | 129.4 | 134.8 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 440.834 (423.694–457.974) | 5.438 (5.027–5.849) | 1.322 | 181.1 | 183.4 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 2,563.676 (2,349.765–2,777.587) | 31.282 (30.850–31.715) | 0.644 | 526.3 | 530.7 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 27.006 (26.866–27.147) | 10.232 (9.771–10.693) | 0.211 | 319.2 | 323.5 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 80.954 (78.034–83.874) | 9.264 (8.664–9.863) | 0.191 | 524.3 | 526.8 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 9.878 (9.792–9.963) | 119.223 (118.043–120.404) | 397.411 | 89.8 | 146.6 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 8.673 (8.644–8.702) | 107.816 (107.543–108.089) | 359.387 | 89.8 | 146.0 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 6.782 (6.457–7.108) | 91.558 (91.415–91.700) | 305.192 | 127.9 | 183.2 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 118.447 (115.240–121.653) | 1.071 (1.064–1.077) | 0.017 | 191.3 | 209.1 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 136.317 (130.050–142.583) | 1.217 (1.182–1.252) | 0.020 | 195.8 | 217.5 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 100.843 (98.116–103.570) | 1.001 (0.961–1.041) | 0.016 | 205.6 | 206.0 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 1,517.032 (1,510.275–1,523.789) | 2.865 (2.765–2.966) | 0.024 | 368.6 | 401.3 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 1,965.669 (1,714.189–2,217.149) | 4.505 (4.251–4.758) | 0.038 | 368.3 | 401.7 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 635.314 (630.064–640.565) | 1.242 (1.212–1.271) | 0.011 | 295.1 | 296.9 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 342.349 (315.996–368.702) | 4.037 (4.004–4.070) | 0.034 | 550.3 | 604.2 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 177.932 (169.445–186.418) | 3.338 (3.328–3.347) | 0.028 | 550.4 | 604.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 124.052 (120.184–127.920) | 1.784 (1.770–1.798) | 0.015 | 396.5 | 398.3 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 242.181 (237.357–247.004) | 5.361 (5.264–5.458) | 0.134 | 621.6 | 684.4 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 101.533 (101.214–101.852) | 3.406 (3.362–3.451) | 0.085 | 619.2 | 680.6 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 79.118 (77.379–80.857) | 2.476 (2.405–2.547) | 0.062 | 431.9 | 434.7 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 24.661 (24.408–24.913) | 0.201 (0.200–0.202) | 0.021 | 106.3 | 109.1 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 18.559 (18.377–18.740) | 0.161 (0.158–0.164) | 0.017 | 106.3 | 109.1 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 13.785 (13.567–14.004) | 0.199 (0.143–0.255) | 0.021 | 142.3 | 142.5 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 1,670.305 (1,587.590–1,753.021) | 0.991 (0.975–1.007) | 0.021 | 326.5 | 336.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 39.368 (37.704–41.033) | 0.633 (0.538–0.727) | 0.014 | 283.2 | 292.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 615.804 (612.536–619.073) | 0.225 (0.224–0.227) | 0.005 | 320.6 | 321.0 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 1.760 (1.745–1.775) | 0.511 (0.427–0.595) | 0.005 | 77.9 | 83.4 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 1.917 (1.873–1.960) | 0.421 (0.418–0.423) | 0.004 | 78.5 | 83.9 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 3.356 (3.278–3.435) | 0.358 (0.347–0.368) | 0.003 | 133.6 | 134.1 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 175.186 (172.635–177.738) | 5.324 (4.999–5.649) | 0.175 | 146.7 | 146.9 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 7.060 (6.959–7.160) | 2.770 (2.081–3.459) | 0.091 | 114.0 | 114.3 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 9.972 (9.963–9.981) | 4.593 (3.196–5.991) | 0.151 | 170.8 | 177.4 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 47,296.502 (39,005.023–55,587.981) | 45.364 (10.455–80.273) | 0.064 | 434.5 | 420.1 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 36.598 (34.912–38.283) | 7.033 (6.829–7.237) | 0.010 | 329.3 | 340.5 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 37,866.776 (35,309.774–40,423.778) | 2.400 (2.382–2.417) | 0.003 | 404.4 | 387.0 |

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
