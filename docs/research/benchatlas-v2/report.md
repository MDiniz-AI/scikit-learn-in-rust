# BenchAtlas: old Rust / new Rust / Python

36 local datasets, 71 scored cases. Rust `fdfa44132d8e16ef243500d90043070a6d5f2d42` and `b872b275620a2f8d2e76eaf9173f906378615cf2` are release Python extensions. Python means scikit-learn 1.10.0. Apple M5 Pro, macOS-26.4.1-arm64-arm-64bit, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, one thread requested per engine.

**Every triple is old Rust / new Rust / Python.** The last column is old Rust time divided by new Rust time; values below 1 mean a slowdown. Response time covers the entire query set. RSS is sampled worker memory, including the runtime and inputs; it excludes the data-preparation process. Old/new prediction hashes matched in 63 of 71 cases.

For 6 dense multi-output Ridge cases, new Rust and scikit-learn each had to match an independent augmented least-squares solution to 1e-8 absolute error on every output. See the per-case maximum errors below.

Sparse indicator Ridge used an independent normal-equation solve. New Rust agreed within 1e-8 and scikit-learn within 1e-7 absolute error. scikit-learn solver settings: rossmann lsqr at tol=1e-10; taxi sparse_cg at tol=1e-12.

1 round(s) × 2 timed calls per engine after a separate RSS warm-up. Median of round medians. For repeated seeds or folds: mean quality, median times and speedups, maximum sampled RSS. These are local measurements. Seeds in different libraries do not necessarily produce the same trees.

| Dataset · model | Metric | Quality | Fit ms | Response ms | Peak MiB | Fit / response speedup |
|---|---|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | ROC AUC ↑ | 0.996032 / 0.996032 / 0.996032 | 0.652 / 0.585 / 3.070 | 0.025 / 0.044 / 0.151 | 62.0 / 61.5 / 118.6 | 1.11× / 0.58× |
| cancer · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.998512 / 0.998512 / 0.997024 | 12.718 / 7.554 / 45.595 | 0.554 / 1.121 / 1.972 | 62.8 / 62.4 / 127.8 | 1.68× / 0.49× |
| cancer · HistGradientBoostingClassifier | ROC AUC ↑ | 0.996362 / 0.996362 / 0.996362 | 8.077 / 7.173 / 34.337 | 0.088 / 0.090 / 0.384 | 61.5 / 61.4 / 127.5 | 1.13× / 0.99× |
| concrete · Ridge | RMSE ↓ | 9.796411 / 9.796411 / 9.796411 | 0.050 / 0.077 / 0.920 | 0.011 / 0.017 / 0.212 | 61.7 / 61.2 / 118.3 | 0.65× / 0.66× |
| concrete · ExtraTreesRegressor (32 trees) | RMSE ↓ | 5.234042 / 5.234042 / 5.424042 | 38.639 / 47.093 / 79.285 | 20.572 / 3.729 / 3.106 | 66.6 / 64.5 / 132.2 | 0.82× / 5.52× |
| concrete · HistGradientBoostingRegressor | RMSE ↓ | 5.477883 / 5.477883 / 5.477883 | 7.386 / 8.283 / 31.201 | 0.370 / 0.319 / 0.626 | 62.0 / 62.1 / 127.4 | 0.89× / 1.16× |
| bike · Ridge | MAE ↓ | 168.235735 / 168.235735 / 168.235735 | 0.545 / 0.545 / 1.454 | 0.044 / 0.029 / 0.323 | 63.7 / 64.0 / 119.4 | 1.00× / 1.52× |
| bike · Ridge calendar | MAE ↓ | 85.129493 / 85.129493 / 85.129493 | 9.581 / 15.757 / 8.044 | 0.180 / 0.341 / 0.307 | 82.1 / 81.8 / 136.4 | 0.61× / 0.53× |
| bike · ExtraTreesRegressor (32 trees) | MAE ↓ | 71.515774 / 71.515774 / 71.675632 | 533.327 / 408.457 / 317.473 | 59.109 / 50.375 / 24.871 | 87.6 / 89.7 / 169.6 | 1.31× / 1.17× |
| bike · HistGradientBoostingRegressor | MAE ↓ | 74.225283 / 74.225283 / 74.225283 | 101.876 / 101.126 / 42.551 | 0.778 / 0.577 / 2.753 | 64.4 / 64.7 / 127.9 | 1.01× / 1.35× |
| housing · Ridge | RMSE ↓ | 70056.110058 / 70056.110058 / 70056.110058 | 1.596 / 1.151 / 1.581 | 0.066 / 0.054 / 0.109 | 67.1 / 67.0 / 122.6 | 1.39× / 1.22× |
| housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 56490.403819 / 56490.403819 / 55111.230519 | 2,034.411 / 1,259.779 / 1,269.375 | 249.871 / 52.400 / 60.222 | 95.8 / 93.6 / 177.8 | 1.61× / 4.77× |
| housing · HistGradientBoostingRegressor | RMSE ↓ | 56578.521862 / 56578.521862 / 56578.521866 | 126.757 / 117.078 / 69.147 | 1.864 / 1.556 / 6.283 | 68.3 / 68.3 / 130.4 | 1.08× / 1.20× |
| bank · LogisticRegression | AP ↑ | 0.410906 / 0.410906 / 0.410914 | 45.137 / 70.383 / 22.995 | 0.534 / 0.697 / 0.420 | 99.7 / 99.2 / 137.8 | 0.64× / 0.77× |
| bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.428640 / 0.428640 / 0.429022 | 2,989.983 / 4,577.990 / 1,230.552 | 80.605 / 97.459 / 60.505 | 110.9 / 111.3 / 171.8 | 0.65× / 0.83× |
| bank · HistGradientBoostingClassifier | AP ↑ | 0.460730 / 0.460730 / 0.460730 | 1,299.403 / 1,143.265 / 570.428 | 3.633 / 2.956 / 19.998 | 102.0 / 102.0 / 151.4 | 1.14× / 1.23× |
| fraud · LogisticRegression | AP ↑ | 0.737544 / 0.737544 / 0.740412 | 579.727 / 293.092 / 221.007 | 2.534 / 7.920 / 3.222 | 208.2 / 212.7 / 203.9 | 1.98× / 0.32× |
| fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.785131 / 0.785131 / 0.795105 | 18,177.923 / 17,021.340 / 6,706.760 | 561.797 / 424.472 / 122.761 | 227.8 / 225.8 / 270.1 | 1.07× / 1.32× |
| fraud · HistGradientBoostingClassifier | AP ↑ | 0.722263 / 0.722263 / 0.722263 | 2,377.801 / 2,803.649 / 1,364.889 | 28.572 / 28.783 / 45.455 | 239.7 / 229.8 / 278.4 | 0.85× / 0.99× |
| har · LogisticRegression | Macro F1 ↑ | 0.954473 / 0.954473 / 0.954675 | 5,407.935 / 1,824.864 / 527.827 | 13.773 / 5.669 / 1.477 | 150.9 / 151.4 / 167.6 | 2.96× / 2.43× |
| har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.926774 / 0.926774 / 0.929380 | 2,697.693 / 1,334.154 / 577.640 | 35.534 / 23.101 / 14.710 | 155.7 / 155.4 / 200.2 | 2.02× / 1.54× |
| har · HistGradientBoostingClassifier | Macro F1 ↑ | 0.928265 / 0.928265 / 0.927594 | 10,766.481 / 9,136.324 / 5,620.245 | 16.227 / 31.338 / 79.409 | 157.2 / 156.6 / 214.2 | 1.18× / 0.52× |
| cover · LogisticRegression | Accuracy ↑ | 0.723579 / 0.723579 / 0.723458 | 157,457.321 / 25,215.306 / 16,488.143 | 70.045 / 24.669 / 13.297 | 514.6 / 571.0 / 424.7 | 6.24× / 2.84× |
| fashion · RidgeClassifier | Accuracy ↑ | 0.811200 / 0.811200 / 0.811200 | 56,487.703 / 794.698 / 303.384 | 16.846 / 27.069 / 5.065 | 1639.4 / 925.0 / 1291.9 | 71.08× / 0.62× |
| news · MultinomialNB | Macro F1 ↑ | 0.671604 / 0.671604 / 0.671604 | 8.544 / 9.023 / 15.974 | 34.310 / 11.346 / 9.499 | 117.3 / 117.2 / 158.3 | 0.95× / 3.02× |
| imdb · MultinomialNB | Accuracy ↑ | 0.818960 / 0.818960 / 0.818960 | 11.673 / 11.796 / 8.098 | 28.079 / 23.811 / 18.308 | 220.3 / 222.0 / 189.2 | 0.99× / 1.18× |
| movies · Ridge | RMSE ↓ | 0.953641 / 0.953641 / 0.953641 | 131.167 / 137.093 / 36.041 | 0.193 / 0.190 / 0.113 | 77.1 / 73.9 / 127.8 | 0.96× / 1.02× |
| adult · LogisticRegression | ROC AUC ↑ | 0.904374 / 0.904374 / 0.904367 | 132.235 / 128.423 / 43.808 | 1.484 / 1.577 / 0.680 | 143.1 / 143.0 / 159.7 | 1.03× / 0.94× |
| ames · Ridge | Log RMSE ↓ | 0.125223 / 0.125223 / 0.125223 | 8.237 / 8.618 / 2.512 | 0.053 / 0.053 / 0.090 | 68.5 / 68.0 / 126.0 | 0.96× / 0.99× |
| ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.541781 / 0.541781 / 0.558710 | 12.069 / 11.823 / 26.738 | 11.179 / 11.230 / 7.657 | 73.0 / 72.3 / 134.6 | 1.02× / 1.00× |
| energy · Ridge (n=5) | Mean load RMSE ↓ | 4.408387 / 4.408522 / 4.408522 | 0.128 / 0.059 / 0.497 | 0.009 / 0.009 / 0.083 | 61.6 / 61.9 / 119.0 | 2.19× / 0.93× |
| thyroid · IsolationForest (64 trees) (n=3) | AP ↑ | 0.307673 / 0.307673 / 0.333766 | 1.402 / 1.512 / 60.917 | 5.913 / 6.211 / 7.862 | 61.5 / 61.9 / 128.1 | 0.79× / 0.99× |
| shuttle · IsolationForest (64 trees) (n=3) | AP ↑ | 0.975565 / 0.975565 / 0.970071 | 1.535 / 1.533 / 62.926 | 38.873 / 38.049 / 34.719 | 67.9 / 68.0 / 135.7 | 0.94× / 1.01× |
| veterans · LogisticRegression (n=5) | C-index ↑ | 0.713522 / 0.713522 / 0.713522 | 4.697 / 3.396 / 4.215 | 0.017 / 0.020 / 0.111 | 65.7 / 65.3 / 119.7 | 1.23× / 1.00× |
| electricity · GaussianNB raw | Accuracy ↑ | 0.724883 / 0.724883 / 0.724883 | 948.966 / 5,584.282 / 16,911.681 | 245.074 / 1,528.421 / 7,621.032 | 65.1 / 64.8 / 111.0 | 0.17× / 0.16× |
| electricity · GaussianNB history | Accuracy ↑ | 0.899102 / 0.899102 / 0.899102 | 619.921 / 546.832 / 11,765.352 | 136.439 / 133.520 / 5,071.934 | 62.9 / 62.9 / 109.4 | 1.13× / 1.02× |
| digits · KMeans (n=3) | ARI ↑ | 0.506851 / 0.506851 / 0.506851 | 15.130 / 11.008 / 4.259 | 0.743 / 0.432 / 0.345 | 65.5 / 65.0 / 130.6 | 1.45× / 1.52× |
| mnist · KMeans pixels | ARI ↑ | 0.403808 / 0.403808 / 0.403808 | 17,454.267 / 4,723.618 / 1,952.316 | 110.794 / 33.013 / 9.143 | 902.5 / 900.8 / 911.1 | 3.70× / 3.36× |
| mnist · KMeans PCA32 | ARI ↑ | 0.399322 / 0.399322 / 0.399322 | 321.075 / 270.224 / 156.618 | 2.757 / 1.411 / 0.940 | 99.1 / 98.2 / 160.0 | 1.19× / 1.95× |
| cifar · RidgeClassifier | Accuracy ↑ | 0.407100 / 0.407100 / 0.407100 | 3,003.387 / 42.779 / 45.842 | 3.803 / 3.126 / 1.258 | 398.1 / 249.9 / 369.5 | 70.21× / 1.22× |
| esc · RidgeClassifier (n=5) | Accuracy ↑ | 0.279500 / 0.279500 / 0.279500 | 41.689 / 3.132 / 3.977 | 0.336 / 0.323 / 0.311 | 75.7 / 69.4 / 130.8 | 14.96× / 1.04× |
| mol · ExtraTreesClassifier (32 trees) | ROC AUC ↑ | 0.764042 / 0.764042 / 0.757127 | 7,164.647 / 11,687.284 / 1,381.538 | 23.501 / 25.797 / 9.319 | 137.4 / 137.5 / 184.6 | 0.61× / 0.91× |
| arxiv · RidgeClassifier | Accuracy ↑ | 0.468695 / 0.468695 / 0.468695 | 4,907.045 / 191.077 / 175.501 | 56.570 / 33.592 / 21.233 | 528.0 / 350.9 / 524.5 | 25.68× / 1.68× |
| beir · TfidfTransformer | NDCG@10 ↑ | 0.628553 / 0.628553 / 0.628553 | 16.323 / 16.826 / 42.129 | 220.013 / 159.563 / 358.679 | 146.1 / 146.4 / 183.3 | 0.97× / 1.38× |
| credit · LogisticRegression | ROC AUC ↑ | 0.737887 / 0.737887 / 0.737893 | 693.352 / 716.533 / 469.658 | 5.937 / 2.610 / 2.400 | 206.9 / 212.1 / 207.3 | 0.97× / 2.28× |
| ieee · LogisticRegression | ROC AUC ↑ | 0.768767 / 0.768767 / 0.770620 | 2,804.365 / 3,981.279 / 3,057.333 | 7.853 / 5.615 / 3.866 | 402.0 / 401.4 / 298.5 | 0.70× / 1.40× |
| porto · LogisticRegression | GINI ↑ | 0.251322 / 0.251322 / 0.251319 | 667.622 / 678.432 / 291.707 | 10.012 / 8.523 / 3.807 | 603.3 / 604.6 / 399.9 | 0.98× / 1.17× |
| santander · LogisticRegression | ROC AUC ↑ | 0.859873 / 0.859873 / 0.859862 | 5,046.394 / 1,480.329 / 745.372 | 11.031 / 23.222 / 6.031 | 689.2 / 689.5 / 437.5 | 3.41× / 0.48× |
| olist · LogisticRegression | AP ↑ | 0.131817 / 0.131817 / 0.131604 | 175.442 / 88.718 / 86.672 | 1.383 / 0.450 / 0.783 | 111.6 / 110.7 / 146.2 | 1.98× / 3.07× |
| rossmann · Ridge | RMSPE ↓ | 0.187606 / 0.187606 / 0.187606 | 2,485.408 / 132.632 / 4,292.705 | 1.448 / 1.519 / 0.684 | 336.5 / 344.0 / 320.5 | 18.74× / 0.95× |
| amazon · Ridge | NDCG@10 ↑ | 0.018625 / 0.018625 / 0.018625 | 3.723 / 3.646 / 11.721 | 1.025 / 0.739 / 1.228 | 84.0 / 84.0 / 135.9 | 1.02× / 1.39× |
| m5 · Ridge | WRMSSE ↓ | 0.749083 / 0.749083 / 0.749083 | 485.967 / 94.611 / 12.589 | 7.050 / 27.890 / 3.323 | 146.7 / 120.8 / 177.8 | 5.14× / 0.25× |
| taxi · Ridge | MAE ↓ | 7.808419 / 7.808419 / 7.808419 | 76,524.791 / 56.332 / 47,960.308 | 9.276 / 10.706 / 2.859 | 433.7 / 408.6 / 406.9 | 1358.45× / 0.87× |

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
- fashion · RidgeClassifier: max absolute old/new margin difference 3.65e-11
- news · MultinomialNB: max absolute new Rust/Python probability gap 3.343e-13; log_loss 1.134386 / 1.134386 / 1.134386
- imdb · MultinomialNB: max absolute new Rust/Python probability gap 6.317e-14; log_loss 0.421364 / 0.421364 / 0.421364
- movies · Ridge: control 1.033411
- adult · LogisticRegression: max absolute new Rust/Python probability gap 0.007939; log_loss 0.319707 / 0.319707 / 0.319680; brier 0.101864 / 0.101864 / 0.101865; steps 30 / 30 / 33; by_sex {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18572744014732964}, "Female": {"count": 5421, "error": 0.07083563918096292}} / {"Male": {"count": 10860, "error": 0.18554327808471455}, "Female": {"count": 5421, "error": 0.07083563918096292}}
- ecg · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.4062; log_loss 0.421581 / 0.421581 / 0.438161; adjusted_macro_f1 0.587368 / 0.587368 / 0.601206; recall [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9992386752950133, 0.9509433962264151, 0.2441860465116279, 0.2914285714285714, 0.0] / [0.9984773505900266, 0.9528301886792453, 0.27906976744186046, 0.33714285714285713, 0.0]; adjusted_recall [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9897221164826798, 0.8874213836477988, 0.5, 0.44, 0.22727272727272727] / [0.9870574800152265, 0.8968553459119497, 0.5, 0.5085714285714286, 0.2727272727272727]
- energy · Ridge fold1: max absolute error vs augmented solve 1.28e-13 / 9.31e-13 / 5.18e-12; heating 3.445350 / 3.445350 / 3.445350; cooling 4.076096 / 4.076096 / 4.076096
- energy · Ridge fold2: max absolute error vs augmented solve 1.6e-13 / 9.45e-13 / 3.84e-12; heating 3.303579 / 3.303579 / 3.303579; cooling 4.471024 / 4.471024 / 4.471024
- energy · Ridge fold3: max absolute error vs augmented solve 0.0136 / 8.17e-14 / 6.96e-13; heating 1.526798 / 1.527755 / 1.527755; cooling 2.142492 / 2.142892 / 2.142892
- energy · Ridge fold4: max absolute error vs augmented solve 4.8e-14 / 8.53e-14 / 1.28e-13; heating 5.903902 / 5.903902 / 5.903902; cooling 5.659563 / 5.659563 / 5.659563
- energy · Ridge fold5: max absolute error vs augmented solve 7.82e-14 / 4.26e-14 / 9.77e-14; heating 6.724496 / 6.724496 / 6.724496; cooling 6.830568 / 6.830568 / 6.830568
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
- mnist · KMeans PCA32: PCA reconstruction MSE 0.016828; shared PCA fit and transforms 2,078.0 ms (one run); steps 30 / 30 / 30; inertia 1.55048e+06 / 1.55048e+06 / 1.55048e+06
- cifar · RidgeClassifier: max absolute old/new margin difference 2.82e-12
- esc · RidgeClassifier fold1: max absolute old/new margin difference 1.95e-12
- esc · RidgeClassifier fold2: max absolute old/new margin difference 1.72e-12
- esc · RidgeClassifier fold3: max absolute old/new margin difference 1.67e-12
- esc · RidgeClassifier fold4: max absolute old/new margin difference 2.54e-12
- esc · RidgeClassifier fold5: max absolute old/new margin difference 7.52e-12
- mol · ExtraTreesClassifier (32 trees): max absolute new Rust/Python probability gap 0.5312; log_loss 0.125864 / 0.125864 / 0.132560
- arxiv · RidgeClassifier: max absolute old/new margin difference 1.46e-13
- beir · TfidfTransformer: control 0.659629
- credit · LogisticRegression: max absolute new Rust/Python probability gap 0.01354; log_loss 0.251825 / 0.251825 / 0.251824; steps 20 / 20 / 21
- ieee · LogisticRegression: max absolute new Rust/Python probability gap 0.05866; log_loss 0.132355 / 0.132355 / 0.131985; steps 108 / 108 / 100
- porto · LogisticRegression: max absolute new Rust/Python probability gap 0.002789; log_loss 0.152748 / 0.152748 / 0.152748; steps 14 / 14 / 14
- santander · LogisticRegression: max absolute new Rust/Python probability gap 0.00228; log_loss 0.232775 / 0.232775 / 0.232782; steps 8 / 8 / 8
- olist · LogisticRegression: max absolute new Rust/Python probability gap 0.001735; log_loss 0.293903 / 0.293903 / 0.293903; steps 11 / 11 / 11
- rossmann · Ridge: max absolute error vs sparse solve 1.98e-08 / 1.99e-13 / 2e-08; closure_errors 0 / 0 / 0
- amazon · Ridge: control 0.010542
- m5 · Ridge: control 0.869701; max absolute error vs augmented solve 1.76e-11 / 1.78e-11 / 3.02e-10
- taxi · Ridge: training pickup-zone median 7.640380 min MAE; pickup zone/hour/weekend median 7.413559 min; max absolute error vs sparse solve 0.000703 / 5.25e-10 / 3.75e-08

## Individual cases and timing ranges

Ranges span all timed calls. The two memory columns are per-phase peaks. The online case uses summed update and prediction time and one shared replay peak. The retrieval case includes indexing and ranking. Unsupervised fits receive no labels.

| Case | Train / query × features | Engine | Score | Fit ms (range) | Response ms (range) | µs/query | Fit MiB | Query MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| cancer · LogisticRegression | 455 / 114 × 30 | Old Rust | 0.996032 | 0.652 (0.624–0.680) | 0.025 (0.009–0.041) | 0.220 | 61.6 | 62.0 |
| cancer · LogisticRegression | 455 / 114 × 30 | New Rust | 0.996032 | 0.585 (0.526–0.644) | 0.044 (0.011–0.076) | 0.382 | 61.1 | 61.5 |
| cancer · LogisticRegression | 455 / 114 × 30 | Python | 0.996032 | 3.070 (2.898–3.242) | 0.151 (0.112–0.189) | 1.320 | 118.6 | 118.6 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Old Rust | 0.998512 | 12.718 (8.090–17.347) | 0.554 (0.518–0.590) | 4.860 | 62.3 | 62.8 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | New Rust | 0.998512 | 7.554 (7.481–7.627) | 1.121 (0.987–1.254) | 9.831 | 62.1 | 62.4 |
| cancer · ExtraTreesClassifier (32 trees) | 455 / 114 × 30 | Python | 0.997024 | 45.595 (39.433–51.757) | 1.972 (1.705–2.239) | 17.299 | 127.7 | 127.8 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Old Rust | 0.996362 | 8.077 (6.798–9.356) | 0.088 (0.067–0.110) | 0.775 | 61.3 | 61.5 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | New Rust | 0.996362 | 7.173 (6.976–7.369) | 0.090 (0.070–0.110) | 0.787 | 61.1 | 61.4 |
| cancer · HistGradientBoostingClassifier | 455 / 114 × 30 | Python | 0.996362 | 34.337 (28.789–39.885) | 0.384 (0.337–0.430) | 3.367 | 127.5 | 127.5 |
| concrete · Ridge | 824 / 206 × 8 | Old Rust | 9.796411 | 0.050 (0.039–0.062) | 0.011 (0.004–0.018) | 0.055 | 61.4 | 61.7 |
| concrete · Ridge | 824 / 206 × 8 | New Rust | 9.796411 | 0.077 (0.039–0.116) | 0.017 (0.005–0.030) | 0.084 | 61.0 | 61.2 |
| concrete · Ridge | 824 / 206 × 8 | Python | 9.796411 | 0.920 (0.838–1.002) | 0.212 (0.091–0.333) | 1.028 | 118.2 | 118.3 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Old Rust | 5.234042 | 38.639 (38.486–38.793) | 20.572 (13.806–27.338) | 99.865 | 64.1 | 66.6 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | New Rust | 5.234042 | 47.093 (42.669–51.518) | 3.729 (2.266–5.193) | 18.103 | 63.8 | 64.5 |
| concrete · ExtraTreesRegressor (32 trees) | 824 / 206 × 8 | Python | 5.424042 | 79.285 (63.809–94.761) | 3.106 (2.527–3.685) | 15.076 | 130.0 | 132.2 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Old Rust | 5.477883 | 7.386 (7.050–7.722) | 0.370 (0.361–0.379) | 1.797 | 61.7 | 62.0 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | New Rust | 5.477883 | 8.283 (6.894–9.673) | 0.319 (0.290–0.348) | 1.548 | 61.9 | 62.1 |
| concrete · HistGradientBoostingRegressor | 824 / 206 × 8 | Python | 5.477883 | 31.201 (26.876–35.526) | 0.626 (0.585–0.668) | 3.041 | 127.4 | 127.4 |
| bike · Ridge | 13,903 / 3,476 × 7 | Old Rust | 168.235735 | 0.545 (0.489–0.600) | 0.044 (0.032–0.057) | 0.013 | 63.4 | 63.7 |
| bike · Ridge | 13,903 / 3,476 × 7 | New Rust | 168.235735 | 0.545 (0.507–0.582) | 0.029 (0.027–0.032) | 0.008 | 63.0 | 64.0 |
| bike · Ridge | 13,903 / 3,476 × 7 | Python | 168.235735 | 1.454 (1.350–1.558) | 0.323 (0.231–0.415) | 0.093 | 119.3 | 119.4 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Old Rust | 85.129493 | 9.581 (9.013–10.148) | 0.180 (0.174–0.186) | 0.052 | 79.2 | 82.1 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | New Rust | 85.129493 | 15.757 (12.881–18.634) | 0.341 (0.224–0.457) | 0.098 | 79.4 | 81.8 |
| bike · Ridge calendar | 13,903 / 3,476 × 75 | Python | 85.129493 | 8.044 (7.288–8.799) | 0.307 (0.204–0.410) | 0.088 | 136.3 | 136.4 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Old Rust | 71.515774 | 533.327 (495.084–571.570) | 59.109 (48.442–69.776) | 17.005 | 79.5 | 87.6 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | New Rust | 71.515774 | 408.457 (372.240–444.674) | 50.375 (44.328–56.421) | 14.492 | 79.2 | 89.7 |
| bike · ExtraTreesRegressor (32 trees) | 13,903 / 3,476 × 7 | Python | 71.675632 | 317.473 (310.437–324.508) | 24.871 (8.836–40.905) | 7.155 | 156.9 | 169.6 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Old Rust | 74.225283 | 101.876 (87.350–116.401) | 0.778 (0.609–0.946) | 0.224 | 63.8 | 64.4 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | New Rust | 74.225283 | 101.126 (96.376–105.877) | 0.577 (0.532–0.622) | 0.166 | 63.2 | 64.7 |
| bike · HistGradientBoostingRegressor | 13,903 / 3,476 × 7 | Python | 74.225283 | 42.551 (42.262–42.840) | 2.753 (2.620–2.887) | 0.792 | 127.8 | 127.9 |
| housing · Ridge | 16,512 / 4,128 × 13 | Old Rust | 70056.110058 | 1.596 (1.062–2.129) | 0.066 (0.049–0.082) | 0.016 | 64.8 | 67.1 |
| housing · Ridge | 16,512 / 4,128 × 13 | New Rust | 70056.110058 | 1.151 (1.067–1.235) | 0.054 (0.052–0.055) | 0.013 | 64.8 | 67.0 |
| housing · Ridge | 16,512 / 4,128 × 13 | Python | 70056.110058 | 1.581 (1.422–1.740) | 0.109 (0.104–0.115) | 0.026 | 122.6 | 122.6 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Old Rust | 56490.403819 | 2,034.411 (1,971.713–2,097.109) | 249.871 (231.785–267.956) | 60.531 | 83.1 | 95.8 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | New Rust | 56490.403819 | 1,259.779 (997.942–1,521.615) | 52.400 (39.233–65.568) | 12.694 | 82.7 | 93.6 |
| housing · ExtraTreesRegressor (32 trees) | 16,512 / 4,128 × 13 | Python | 55111.230519 | 1,269.375 (1,212.133–1,326.617) | 60.222 (51.637–68.806) | 14.589 | 168.7 | 177.8 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Old Rust | 56578.521862 | 126.757 (117.884–135.629) | 1.864 (1.744–1.984) | 0.452 | 65.7 | 68.3 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | New Rust | 56578.521862 | 117.078 (115.039–119.118) | 1.556 (1.541–1.571) | 0.377 | 65.7 | 68.3 |
| housing · HistGradientBoostingRegressor | 16,512 / 4,128 × 13 | Python | 56578.521866 | 69.147 (68.359–69.935) | 6.283 (6.257–6.309) | 1.522 | 130.2 | 130.4 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Old Rust | 0.410906 | 45.137 (44.936–45.338) | 0.534 (0.519–0.550) | 0.059 | 95.1 | 99.7 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | New Rust | 0.410906 | 70.383 (63.373–77.394) | 0.697 (0.673–0.722) | 0.077 | 94.3 | 99.2 |
| bank · LogisticRegression | 36,168 / 9,043 × 50 | Python | 0.410914 | 22.995 (17.601–28.389) | 0.420 (0.353–0.487) | 0.046 | 137.8 | 137.8 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Old Rust | 0.428640 | 2,989.983 (2,871.364–3,108.602) | 80.605 (78.535–82.675) | 8.914 | 104.2 | 110.9 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | New Rust | 0.428640 | 4,577.990 (3,609.893–5,546.087) | 97.459 (86.046–108.872) | 10.777 | 103.5 | 111.3 |
| bank · ExtraTreesClassifier (32 trees) | 36,168 / 9,043 × 50 | Python | 0.429022 | 1,230.552 (1,226.437–1,234.667) | 60.505 (46.560–74.450) | 6.691 | 167.5 | 171.8 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Old Rust | 0.460730 | 1,299.403 (1,080.606–1,518.200) | 3.633 (3.478–3.788) | 0.402 | 97.2 | 102.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | New Rust | 0.460730 | 1,143.265 (1,128.350–1,158.180) | 2.956 (2.896–3.015) | 0.327 | 97.2 | 102.0 |
| bank · HistGradientBoostingClassifier | 36,168 / 9,043 × 50 | Python | 0.460730 | 570.428 (520.690–620.166) | 19.998 (17.926–22.070) | 2.211 | 149.3 | 151.4 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Old Rust | 0.737544 | 579.727 (471.752–687.703) | 2.534 (2.308–2.760) | 0.044 | 190.5 | 208.2 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | New Rust | 0.737544 | 293.092 (272.445–313.739) | 7.920 (3.372–12.469) | 0.139 | 193.4 | 212.7 |
| fraud · LogisticRegression | 227,845 / 56,962 × 30 | Python | 0.740412 | 221.007 (219.595–222.419) | 3.222 (1.807–4.638) | 0.057 | 199.4 | 203.9 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Old Rust | 0.785131 | 18,177.923 (17,351.498–19,004.349) | 561.797 (513.608–609.987) | 9.863 | 205.2 | 227.8 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | New Rust | 0.785131 | 17,021.340 (16,940.967–17,101.714) | 424.472 (363.295–485.648) | 7.452 | 202.3 | 225.8 |
| fraud · ExtraTreesClassifier (32 trees) | 227,845 / 56,962 × 30 | Python | 0.795105 | 6,706.760 (6,555.325–6,858.195) | 122.761 (118.609–126.912) | 2.155 | 257.6 | 270.1 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Old Rust | 0.722263 | 2,377.801 (2,358.373–2,397.229) | 28.572 (27.536–29.607) | 0.502 | 205.9 | 239.7 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | New Rust | 0.722263 | 2,803.649 (2,727.535–2,879.763) | 28.783 (28.764–28.801) | 0.505 | 207.0 | 229.8 |
| fraud · HistGradientBoostingClassifier | 227,845 / 56,962 × 30 | Python | 0.722263 | 1,364.889 (1,210.688–1,519.091) | 45.455 (43.339–47.571) | 0.798 | 268.9 | 278.4 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Old Rust | 0.954473 | 5,407.935 (5,165.036–5,650.834) | 13.773 (13.674–13.873) | 4.674 | 137.8 | 150.9 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | New Rust | 0.954473 | 1,824.864 (1,824.028–1,825.700) | 5.669 (5.137–6.202) | 1.924 | 138.2 | 151.4 |
| har · LogisticRegression | 7,352 / 2,947 × 561 | Python | 0.954675 | 527.827 (516.103–539.552) | 1.477 (1.465–1.489) | 0.501 | 166.3 | 167.6 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Old Rust | 0.926774 | 2,697.693 (1,866.623–3,528.764) | 35.534 (22.469–48.598) | 12.058 | 141.0 | 155.7 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | New Rust | 0.926774 | 1,334.154 (1,271.192–1,397.116) | 23.101 (22.833–23.368) | 7.839 | 141.0 | 155.4 |
| har · ExtraTreesClassifier (32 trees) | 7,352 / 2,947 × 561 | Python | 0.929380 | 577.640 (550.652–604.628) | 14.710 (13.769–15.652) | 4.992 | 192.5 | 200.2 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Old Rust | 0.928265 | 10,766.481 (10,052.283–11,480.680) | 16.227 (16.124–16.329) | 5.506 | 143.2 | 157.2 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | New Rust | 0.928265 | 9,136.324 (9,125.569–9,147.080) | 31.338 (31.001–31.675) | 10.634 | 143.5 | 156.6 |
| har · HistGradientBoostingClassifier | 7,352 / 2,947 × 561 | Python | 0.927594 | 5,620.245 (5,476.863–5,763.627) | 79.409 (62.111–96.706) | 26.946 | 205.0 | 214.2 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Old Rust | 0.723579 | 157,457.321 (117,547.600–197,367.042) | 70.045 (69.417–70.673) | 0.603 | 514.6 | 330.1 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | New Rust | 0.723579 | 25,215.306 (22,963.346–27,467.267) | 24.669 (24.313–25.025) | 0.212 | 515.8 | 571.0 |
| cover · LogisticRegression | 464,809 / 116,203 × 54 | Python | 0.723458 | 16,488.143 (14,587.897–18,388.388) | 13.297 (13.190–13.404) | 0.114 | 424.7 | 382.9 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Old Rust | 0.811200 | 56,487.703 (56,106.663–56,868.742) | 16.846 (16.722–16.971) | 1.685 | 1579.4 | 1639.4 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | New Rust | 0.811200 | 794.698 (783.600–805.796) | 27.069 (21.635–32.503) | 2.707 | 862.7 | 925.0 |
| fashion · RidgeClassifier | 60,000 / 10,000 × 784 | Python | 0.811200 | 303.384 (300.854–305.913) | 5.065 (4.823–5.308) | 0.507 | 1291.3 | 1291.9 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Old Rust | 0.671604 | 8.544 (8.165–8.923) | 34.310 (34.141–34.478) | 4.555 | 110.9 | 117.3 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | New Rust | 0.671604 | 9.023 (8.785–9.261) | 11.346 (11.082–11.610) | 1.506 | 111.1 | 117.2 |
| news · MultinomialNB | 11,314 / 7,532 × 39,423 | Python | 0.671604 | 15.974 (14.305–17.642) | 9.499 (9.376–9.623) | 1.261 | 155.6 | 158.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Old Rust | 0.818960 | 11.673 (11.468–11.879) | 28.079 (27.501–28.658) | 1.123 | 218.6 | 220.3 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | New Rust | 0.818960 | 11.796 (11.210–12.383) | 23.811 (23.771–23.851) | 0.952 | 218.7 | 222.0 |
| imdb · MultinomialNB | 25,000 / 25,000 × 44,798 | Python | 0.818960 | 8.098 (7.933–8.263) | 18.308 (17.888–18.729) | 0.732 | 188.0 | 189.2 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Old Rust | 0.953641 | 131.167 (128.034–134.300) | 0.193 (0.172–0.214) | 0.010 | 70.1 | 77.1 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | New Rust | 0.953641 | 137.093 (136.549–137.638) | 0.190 (0.177–0.204) | 0.010 | 71.2 | 73.9 |
| movies · Ridge | 80,000 / 20,000 × 2,593 | Python | 0.953641 | 36.041 (35.779–36.303) | 0.113 (0.101–0.124) | 0.006 | 126.9 | 127.8 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Old Rust | 0.904374 | 132.235 (126.539–137.931) | 1.484 (1.471–1.497) | 0.091 | 129.4 | 143.1 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | New Rust | 0.904374 | 128.423 (125.543–131.303) | 1.577 (1.555–1.599) | 0.097 | 129.3 | 143.0 |
| adult · LogisticRegression | 32,561 / 16,281 × 108 | Python | 0.904367 | 43.808 (42.911–44.704) | 0.680 (0.660–0.699) | 0.042 | 159.7 | 159.7 |
| ames · Ridge | 1,168 / 292 × 301 | Old Rust | 0.125223 | 8.237 (7.859–8.615) | 0.053 (0.050–0.055) | 0.180 | 68.3 | 68.5 |
| ames · Ridge | 1,168 / 292 × 301 | New Rust | 0.125223 | 8.618 (8.601–8.635) | 0.053 (0.051–0.055) | 0.181 | 67.8 | 68.0 |
| ames · Ridge | 1,168 / 292 × 301 | Python | 0.125223 | 2.512 (2.393–2.632) | 0.090 (0.078–0.103) | 0.310 | 125.9 | 126.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Old Rust | 0.541781 | 12.069 (11.838–12.300) | 11.179 (10.721–11.636) | 2.484 | 67.5 | 73.0 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | New Rust | 0.541781 | 11.823 (11.731–11.914) | 11.230 (11.147–11.312) | 2.495 | 66.9 | 72.3 |
| ecg · ExtraTreesClassifier (32 trees) | 500 / 4,500 × 140 | Python | 0.558710 | 26.738 (25.560–27.917) | 7.657 (7.380–7.935) | 1.702 | 132.1 | 134.6 |
| energy · Ridge fold1 | 576 / 192 × 8 | Old Rust | 3.760723 | 0.114 (0.094–0.134) | 0.023 (0.022–0.023) | 0.119 | 60.7 | 60.9 |
| energy · Ridge fold1 | 576 / 192 × 8 | New Rust | 3.760723 | 0.090 (0.052–0.128) | 0.009 (0.006–0.013) | 0.048 | 60.9 | 61.1 |
| energy · Ridge fold1 | 576 / 192 × 8 | Python | 3.760723 | 0.651 (0.541–0.761) | 0.112 (0.082–0.142) | 0.584 | 118.7 | 118.8 |
| energy · Ridge fold2 | 576 / 192 × 8 | Old Rust | 3.887301 | 0.131 (0.104–0.158) | 0.009 (0.004–0.015) | 0.049 | 61.1 | 61.4 |
| energy · Ridge fold2 | 576 / 192 × 8 | New Rust | 3.887301 | 0.065 (0.046–0.085) | 0.010 (0.005–0.015) | 0.053 | 61.6 | 61.8 |
| energy · Ridge fold2 | 576 / 192 × 8 | Python | 3.887301 | 0.477 (0.405–0.549) | 0.069 (0.058–0.080) | 0.359 | 118.9 | 119.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | Old Rust | 1.834645 | 0.094 (0.089–0.099) | 0.004 (0.003–0.006) | 0.034 | 60.8 | 61.0 |
| energy · Ridge fold3 | 640 / 128 × 8 | New Rust | 1.835323 | 0.041 (0.037–0.045) | 0.008 (0.003–0.013) | 0.062 | 60.5 | 60.7 |
| energy · Ridge fold3 | 640 / 128 × 8 | Python | 1.835323 | 0.497 (0.452–0.542) | 0.097 (0.065–0.130) | 0.761 | 118.5 | 118.6 |
| energy · Ridge fold4 | 640 / 128 × 8 | Old Rust | 5.781733 | 0.131 (0.124–0.138) | 0.007 (0.003–0.010) | 0.051 | 60.9 | 61.2 |
| energy · Ridge fold4 | 640 / 128 × 8 | New Rust | 5.781733 | 0.046 (0.038–0.055) | 0.007 (0.003–0.011) | 0.055 | 60.6 | 60.9 |
| energy · Ridge fold4 | 640 / 128 × 8 | Python | 5.781733 | 0.445 (0.372–0.517) | 0.083 (0.056–0.111) | 0.651 | 118.3 | 118.4 |
| energy · Ridge fold5 | 640 / 128 × 8 | Old Rust | 6.777532 | 0.128 (0.114–0.142) | 0.010 (0.005–0.015) | 0.077 | 61.4 | 61.6 |
| energy · Ridge fold5 | 640 / 128 × 8 | New Rust | 6.777532 | 0.059 (0.044–0.073) | 0.014 (0.004–0.024) | 0.111 | 61.6 | 61.9 |
| energy · Ridge fold5 | 640 / 128 × 8 | Python | 6.777532 | 0.521 (0.421–0.621) | 0.071 (0.051–0.091) | 0.554 | 118.4 | 118.5 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Old Rust | 0.285304 | 1.475 (1.274–1.677) | 154.548 (27.794–281.302) | 106.145 | 61.2 | 61.4 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | New Rust | 0.285304 | 10.751 (3.340–18.162) | 7.065 (6.749–7.381) | 4.852 | 61.3 | 61.5 |
| thyroid · IsolationForest (64 trees) seed42 | 5,744 / 1,456 × 6 | Python | 0.331932 | 62.575 (59.597–65.554) | 7.862 (7.731–7.992) | 5.400 | 127.9 | 128.1 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Old Rust | 0.307204 | 1.189 (1.161–1.218) | 5.698 (5.602–5.795) | 3.974 | 61.0 | 61.2 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | New Rust | 0.307204 | 1.512 (1.475–1.548) | 6.211 (5.744–6.677) | 4.331 | 60.9 | 61.4 |
| thyroid · IsolationForest (64 trees) seed43 | 5,766 / 1,434 × 6 | Python | 0.350106 | 60.917 (60.189–61.646) | 7.912 (7.757–8.068) | 5.518 | 127.8 | 128.0 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Old Rust | 0.330511 | 1.402 (1.363–1.440) | 5.913 (5.895–5.931) | 4.101 | 61.2 | 61.5 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | New Rust | 0.330511 | 1.388 (1.239–1.538) | 5.979 (5.829–6.129) | 4.146 | 61.5 | 61.9 |
| thyroid · IsolationForest (64 trees) seed44 | 5,758 / 1,442 × 6 | Python | 0.319259 | 47.062 (45.375–48.749) | 6.618 (6.119–7.117) | 4.589 | 127.6 | 127.8 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Old Rust | 0.977413 | 1.392 (1.324–1.460) | 32.448 (32.378–32.519) | 3.305 | 67.0 | 67.9 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | New Rust | 0.977413 | 1.533 (1.411–1.655) | 32.280 (32.038–32.522) | 3.287 | 66.8 | 67.6 |
| shuttle · IsolationForest (64 trees) seed42 | 39,278 / 9,819 × 9 | Python | 0.984915 | 62.926 (62.381–63.471) | 33.773 (33.517–34.029) | 3.440 | 133.0 | 133.4 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Old Rust | 0.970213 | 1.770 (1.744–1.795) | 38.873 (38.163–39.584) | 3.959 | 66.9 | 67.5 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | New Rust | 0.970213 | 1.888 (1.728–2.048) | 39.728 (39.419–40.037) | 4.046 | 67.1 | 68.0 |
| shuttle · IsolationForest (64 trees) seed43 | 39,278 / 9,819 × 9 | Python | 0.966294 | 60.211 (56.995–63.428) | 34.719 (34.090–35.348) | 3.536 | 134.3 | 135.7 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Old Rust | 0.979068 | 1.535 (1.510–1.560) | 39.383 (39.316–39.449) | 4.011 | 66.7 | 67.5 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | New Rust | 0.979068 | 1.513 (1.426–1.600) | 38.049 (37.770–38.329) | 3.875 | 67.2 | 67.9 |
| shuttle · IsolationForest (64 trees) seed44 | 39,278 / 9,819 × 9 | Python | 0.959005 | 64.816 (64.804–64.827) | 35.320 (34.906–35.735) | 3.597 | 133.2 | 135.0 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Old Rust | 0.676966 | 3.867 (3.774–3.959) | 0.017 (0.011–0.024) | 0.624 | 63.4 | 63.7 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | New Rust | 0.676966 | 3.396 (3.256–3.535) | 0.023 (0.005–0.041) | 0.828 | 63.4 | 65.3 |
| veterans · LogisticRegression fold1 | 11,124 / 28 × 11 | Python | 0.676966 | 4.378 (4.202–4.555) | 0.111 (0.087–0.136) | 3.977 | 119.3 | 119.6 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Old Rust | 0.699438 | 4.938 (4.185–5.692) | 0.022 (0.012–0.032) | 0.777 | 63.2 | 64.2 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | New Rust | 0.699438 | 4.029 (3.944–4.114) | 0.021 (0.007–0.035) | 0.752 | 63.3 | 65.1 |
| veterans · LogisticRegression fold2 | 11,120 / 28 × 11 | Python | 0.699438 | 4.289 (3.788–4.790) | 0.198 (0.124–0.273) | 7.081 | 119.2 | 119.4 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Old Rust | 0.722222 | 4.697 (4.622–4.771) | 0.016 (0.005–0.026) | 0.580 | 63.4 | 65.7 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | New Rust | 0.722222 | 3.552 (3.511–3.593) | 0.007 (0.004–0.009) | 0.252 | 63.5 | 64.9 |
| veterans · LogisticRegression fold3 | 11,242 / 27 × 11 | Python | 0.722222 | 4.215 (4.090–4.340) | 0.111 (0.082–0.140) | 4.107 | 119.1 | 119.1 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Old Rust | 0.706790 | 3.838 (3.808–3.868) | 0.006 (0.004–0.009) | 0.230 | 63.1 | 65.1 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | New Rust | 0.706790 | 3.229 (3.168–3.291) | 0.009 (0.003–0.014) | 0.316 | 63.5 | 63.8 |
| veterans · LogisticRegression fold4 | 11,370 / 27 × 11 | Python | 0.706790 | 3.856 (3.746–3.966) | 0.086 (0.070–0.101) | 3.172 | 119.0 | 119.0 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Old Rust | 0.762195 | 4.742 (4.571–4.913) | 0.020 (0.012–0.028) | 0.738 | 63.3 | 65.1 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | New Rust | 0.762195 | 3.381 (3.332–3.430) | 0.020 (0.016–0.024) | 0.741 | 63.9 | 64.7 |
| veterans · LogisticRegression fold5 | 11,338 / 27 × 11 | Python | 0.762195 | 4.126 (3.827–4.424) | 0.260 (0.212–0.309) | 9.645 | 119.6 | 119.7 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Old Rust | 0.724883 | 948.966 (879.152–1,018.780) | 245.074 (195.437–294.712) | 5.531 | 65.1 | 65.1 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | New Rust | 0.724883 | 5,584.282 (4,558.861–6,609.704) | 1,528.421 (1,289.161–1,767.681) | 34.492 | 64.8 | 64.8 |
| electricity · GaussianNB raw | 1,000 / 44,312 × 8 | Python | 0.724883 | 16,911.681 (15,120.792–18,702.571) | 7,621.032 (6,709.877–8,532.187) | 171.986 | 111.0 | 111.0 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Old Rust | 0.899102 | 619.921 (460.922–778.920) | 136.439 (103.621–169.257) | 3.079 | 62.9 | 62.9 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | New Rust | 0.899102 | 546.832 (465.457–628.208) | 133.520 (115.475–151.565) | 3.013 | 62.9 | 62.9 |
| electricity · GaussianNB history | 1,000 / 44,312 × 3 | Python | 0.899102 | 11,765.352 (9,011.865–14,518.840) | 5,071.934 (3,947.318–6,196.549) | 114.460 | 109.4 | 109.4 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Old Rust | 0.515027 | 24.544 (19.751–29.337) | 0.743 (0.721–0.766) | 0.414 | 63.7 | 64.0 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | New Rust | 0.515027 | 11.061 (10.833–11.289) | 0.408 (0.395–0.422) | 0.227 | 63.7 | 64.8 |
| digits · KMeans seed42 | 1,797 / 1,797 × 64 | Python | 0.515027 | 4.769 (4.750–4.788) | 0.345 (0.317–0.372) | 0.192 | 130.5 | 130.6 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Old Rust | 0.472154 | 10.628 (10.457–10.799) | 0.655 (0.615–0.696) | 0.365 | 63.5 | 65.5 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | New Rust | 0.472154 | 7.347 (6.919–7.776) | 0.432 (0.409–0.454) | 0.240 | 63.9 | 64.2 |
| digits · KMeans seed43 | 1,797 / 1,797 × 64 | Python | 0.472154 | 3.093 (2.973–3.214) | 0.181 (0.171–0.191) | 0.101 | 129.6 | 129.7 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Old Rust | 0.533373 | 15.130 (14.414–15.846) | 0.745 (0.591–0.899) | 0.414 | 63.1 | 64.2 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | New Rust | 0.533373 | 11.008 (10.701–11.314) | 0.506 (0.505–0.507) | 0.281 | 63.8 | 65.0 |
| digits · KMeans seed44 | 1,797 / 1,797 × 64 | Python | 0.533373 | 4.259 (4.033–4.484) | 0.366 (0.325–0.406) | 0.203 | 128.9 | 129.9 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Old Rust | 0.403808 | 17,454.267 (16,768.838–18,139.695) | 110.794 (88.373–133.216) | 11.079 | 841.8 | 902.5 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | New Rust | 0.403808 | 4,723.618 (4,470.645–4,976.591) | 33.013 (32.389–33.636) | 3.301 | 840.3 | 900.8 |
| mnist · KMeans pixels | 60,000 / 10,000 × 784 | Python | 0.403808 | 1,952.316 (1,666.974–2,237.658) | 9.143 (9.036–9.249) | 0.914 | 910.5 | 911.1 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Old Rust | 0.399322 | 321.075 (319.916–322.233) | 2.757 (1.564–3.949) | 0.276 | 95.0 | 99.1 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | New Rust | 0.399322 | 270.224 (250.767–289.681) | 1.411 (1.378–1.444) | 0.141 | 94.5 | 98.2 |
| mnist · KMeans PCA32 | 60,000 / 10,000 × 32 | Python | 0.399322 | 156.618 (126.551–186.685) | 0.940 (0.843–1.037) | 0.094 | 159.9 | 160.0 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Old Rust | 0.407100 | 3,003.387 (2,803.074–3,203.700) | 3.803 (3.401–4.204) | 0.380 | 381.3 | 398.1 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | New Rust | 0.407100 | 42.779 (41.499–44.058) | 3.126 (3.030–3.222) | 0.313 | 233.2 | 249.9 |
| cifar · RidgeClassifier | 50,000 / 10,000 × 192 | Python | 0.407100 | 45.842 (43.644–48.041) | 1.258 (1.254–1.262) | 0.126 | 367.9 | 369.5 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Old Rust | 0.270000 | 40.231 (39.211–41.252) | 0.320 (0.313–0.327) | 0.800 | 68.9 | 70.7 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | New Rust | 0.270000 | 3.238 (2.970–3.507) | 0.323 (0.315–0.330) | 0.807 | 66.7 | 69.0 |
| esc · RidgeClassifier fold1 | 1,600 / 400 × 128 | Python | 0.270000 | 3.977 (3.479–4.474) | 0.436 (0.368–0.504) | 1.090 | 126.0 | 126.1 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Old Rust | 0.280000 | 46.846 (46.660–47.032) | 0.338 (0.319–0.356) | 0.844 | 69.0 | 73.4 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | New Rust | 0.280000 | 3.132 (3.019–3.246) | 0.359 (0.330–0.388) | 0.898 | 66.0 | 69.4 |
| esc · RidgeClassifier fold2 | 1,598 / 400 × 128 | Python | 0.280000 | 4.852 (4.161–5.543) | 0.311 (0.295–0.327) | 0.777 | 125.4 | 129.9 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Old Rust | 0.260000 | 39.537 (39.293–39.782) | 0.334 (0.332–0.336) | 0.835 | 69.1 | 73.0 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | New Rust | 0.260000 | 2.336 (2.335–2.338) | 0.288 (0.272–0.304) | 0.719 | 65.9 | 66.6 |
| esc · RidgeClassifier fold3 | 1,598 / 400 × 128 | Python | 0.260000 | 4.021 (3.916–4.125) | 0.326 (0.229–0.423) | 0.815 | 125.5 | 130.3 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Old Rust | 0.292500 | 43.300 (43.161–43.439) | 0.336 (0.319–0.353) | 0.840 | 69.1 | 75.7 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | New Rust | 0.292500 | 2.824 (2.747–2.901) | 0.323 (0.313–0.332) | 0.806 | 66.3 | 66.6 |
| esc · RidgeClassifier fold4 | 1,597 / 400 × 128 | Python | 0.292500 | 3.148 (2.918–3.378) | 0.258 (0.231–0.286) | 0.645 | 125.6 | 125.8 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Old Rust | 0.295000 | 41.689 (41.415–41.963) | 0.340 (0.315–0.364) | 0.849 | 69.3 | 71.2 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | New Rust | 0.295000 | 3.274 (3.222–3.325) | 0.311 (0.305–0.316) | 0.777 | 66.8 | 67.7 |
| esc · RidgeClassifier fold5 | 1,598 / 400 × 128 | Python | 0.295000 | 3.660 (3.127–4.192) | 0.257 (0.236–0.278) | 0.643 | 125.1 | 130.8 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Old Rust | 0.764042 | 7,164.647 (5,125.322–9,203.973) | 23.501 (23.427–23.575) | 5.714 | 132.0 | 137.4 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | New Rust | 0.764042 | 11,687.284 (10,536.611–12,837.957) | 25.797 (25.491–26.104) | 6.272 | 133.0 | 137.5 |
| mol · ExtraTreesClassifier (32 trees) | 32,901 / 4,113 × 120 | Python | 0.757127 | 1,381.538 (1,367.314–1,395.762) | 9.319 (8.466–10.173) | 2.266 | 181.8 | 184.6 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Old Rust | 0.468695 | 4,907.045 (4,556.230–5,257.860) | 56.570 (54.876–58.264) | 1.164 | 526.1 | 528.0 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | New Rust | 0.468695 | 191.077 (172.886–209.267) | 33.592 (33.072–34.111) | 0.691 | 347.1 | 350.9 |
| arxiv · RidgeClassifier | 90,941 / 48,603 × 128 | Python | 0.468695 | 175.501 (174.048–176.954) | 21.233 (20.911–21.554) | 0.437 | 523.9 | 524.5 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Old Rust | 0.628553 | 16.323 (15.319–17.326) | 220.013 (181.234–258.792) | 733.376 | 89.8 | 146.1 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | New Rust | 0.628553 | 16.826 (15.853–17.798) | 159.563 (146.069–173.056) | 531.875 | 89.9 | 146.4 |
| beir · TfidfTransformer | 5,183 / 300 × 35,899 | Python | 0.628553 | 42.129 (39.824–44.434) | 358.679 (250.087–467.271) | 1195.596 | 128.5 | 183.3 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Old Rust | 0.737887 | 693.352 (578.834–807.871) | 5.937 (4.733–7.142) | 0.097 | 193.1 | 206.9 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | New Rust | 0.737887 | 716.533 (491.826–941.239) | 2.610 (2.399–2.820) | 0.042 | 198.7 | 212.1 |
| credit · LogisticRegression | 246,008 / 61,503 × 28 | Python | 0.737893 | 469.658 (464.961–474.354) | 2.400 (1.808–2.992) | 0.039 | 203.0 | 207.3 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Old Rust | 0.768767 | 2,804.365 (2,742.989–2,865.741) | 7.853 (5.719–9.988) | 0.066 | 368.3 | 402.0 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | New Rust | 0.768767 | 3,981.279 (3,407.670–4,554.887) | 5.615 (5.285–5.944) | 0.048 | 368.1 | 401.4 |
| ieee · LogisticRegression | 472,431 / 118,109 × 35 | Python | 0.770620 | 3,057.333 (2,941.726–3,172.940) | 3.866 (3.790–3.943) | 0.033 | 296.2 | 298.5 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Old Rust | 0.251322 | 667.622 (644.586–690.658) | 10.012 (9.119–10.905) | 0.084 | 550.4 | 603.3 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | New Rust | 0.251322 | 678.432 (675.687–681.177) | 8.523 (8.352–8.695) | 0.072 | 550.8 | 604.6 |
| porto · LogisticRegression | 476,169 / 119,043 × 57 | Python | 0.251319 | 291.707 (274.306–309.108) | 3.807 (3.585–4.029) | 0.032 | 397.4 | 399.9 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Old Rust | 0.859873 | 5,046.394 (2,965.838–7,126.951) | 11.031 (9.938–12.124) | 0.276 | 622.4 | 689.2 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | New Rust | 0.859873 | 1,480.329 (1,358.710–1,601.948) | 23.222 (10.863–35.581) | 0.581 | 621.8 | 689.5 |
| santander · LogisticRegression | 160,000 / 40,000 × 200 | Python | 0.859862 | 745.372 (603.744–887.000) | 6.031 (5.417–6.646) | 0.151 | 436.0 | 437.5 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Old Rust | 0.131817 | 175.442 (156.184–194.700) | 1.383 (0.457–2.309) | 0.143 | 106.9 | 111.6 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | New Rust | 0.131817 | 88.718 (61.781–115.656) | 0.450 (0.443–0.456) | 0.046 | 107.3 | 110.7 |
| olist · LogisticRegression | 74,850 / 9,695 × 34 | Python | 0.131604 | 86.672 (67.355–105.988) | 0.783 (0.572–0.995) | 0.081 | 144.6 | 146.2 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Old Rust | 0.187606 | 2,485.408 (2,466.958–2,503.858) | 1.448 (1.434–1.463) | 0.031 | 327.0 | 336.5 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | New Rust | 0.187606 | 132.632 (91.851–173.412) | 1.519 (1.256–1.782) | 0.032 | 331.2 | 344.0 |
| rossmann · Ridge | 804,056 / 46,830 × 3,382 | Python | 0.187606 | 4,292.705 (2,432.817–6,152.592) | 0.684 (0.585–0.784) | 0.015 | 320.1 | 320.5 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Old Rust | 0.018625 | 3.723 (3.577–3.868) | 1.025 (0.946–1.104) | 0.009 | 78.6 | 84.0 |
| amazon · Ridge | 111,835 / 112,433 × 6 | New Rust | 0.018625 | 3.646 (3.508–3.784) | 0.739 (0.688–0.789) | 0.007 | 77.8 | 84.0 |
| amazon · Ridge | 111,835 / 112,433 × 6 | Python | 0.018625 | 11.721 (11.530–11.913) | 1.228 (1.039–1.416) | 0.011 | 135.4 | 135.9 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Old Rust | 0.749083 | 485.967 (374.671–597.264) | 7.050 (7.026–7.075) | 0.231 | 146.3 | 146.7 |
| m5 · Ridge | 30,490 / 30,490 × 56 | New Rust | 0.749083 | 94.611 (25.098–164.124) | 27.890 (5.191–50.589) | 0.915 | 120.3 | 120.8 |
| m5 · Ridge | 30,490 / 30,490 × 56 | Python | 0.749083 | 12.589 (11.447–13.730) | 3.323 (3.091–3.556) | 0.109 | 170.7 | 177.8 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Old Rust | 7.808419 | 76,524.791 (42,928.062–110,121.521) | 9.276 (9.194–9.359) | 0.013 | 433.7 | 409.8 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | New Rust | 7.808419 | 56.332 (53.334–59.331) | 10.706 (10.668–10.743) | 0.015 | 381.4 | 408.6 |
| taxi · Ridge | 2,255,891 / 707,156 × 291 | Python | 7.808419 | 47,960.308 (46,052.242–49,868.373) | 2.859 (2.781–2.937) | 0.004 | 406.9 | 371.3 |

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
