# When does a logistic warm start help?

When the training rows and penalty stayed the same, both libraries
finished the second fit in zero steps. Raising `alpha` from 1 to 1.1
saved 12 steps on Breast Cancer and 34 on Digits in Rust. Jumping from
1 to 100 cost three extra steps on each dataset.

Each row starts from a separately restored copy of the same fitted
`alpha=1` model. The cold fit ignores the coefficients. The warm fit
reuses them, including the intercept. Both recompute the objective
and gradient and use a fresh L-BFGS history. A zero-step fit still
reads the training data and checks convergence.

| Dataset | New alpha | Rust steps · cold → warm | scikit-learn steps · cold → warm | Warm Rust accuracy ↑ | Warm Rust log loss ↓ |
|---|---:|---:|---:|---:|---:|
| Breast Cancer | 1 | 37 → 0 | 36 → 0 | 0.956140 | 0.105557 |
| Breast Cancer | 1.1 | 34 → 22 | 34 → 21 | 0.956140 | 0.104814 |
| Breast Cancer | 100 | 14 → 17 | 14 → 16 | 0.956140 | 0.169503 |
| Digits | 1 | 107 → 0 | 106 → 0 | 0.963889 | 0.129467 |
| Digits | 1.1 | 104 → 70 | 102 → 63 | 0.963889 | 0.129719 |
| Digits | 100 | 45 → 48 | 43 → 49 | 0.938889 | 0.388815 |

All four fits in each row had the same held-out accuracy. At `alpha=1`,
both Rust fits returned identical probabilities. The largest cold/warm
Rust difference was 0.0001594 on Digits at 1.1, where log loss changed
from 0.129721 to 0.129719. The largest spread in the **training objective**
across four fits was 5.33 × 10⁻¹¹. The [runner](../../benchmarks/logistic_refit.py)
recomputes it as the average negative log probability of the training
labels plus `alpha * sum(coef ** 2) / (2 * n_train)`.

## Use the last fit

```python
from sklearn_rust import LogisticRegression

model = LogisticRegression(warm_start=True, max_iter=1000, tol=1e-7)
model.fit(X, y)
model.set_params(alpha=1.1).fit(X, y)
```

Keep the feature order and class count fixed. Binary models use one
coefficient row for the positive class. Multiclass rows follow sorted
class positions: renaming the labels does not remap rows by name.
The refit uses the current `coef_` and, when enabled, `intercept_`.
Changing weights, `class_weight`, `fit_intercept` or `l1_ratio` changes
the problem being solved. `warm_start=False` restores the cold start.
Use `clone` to copy only the parameters. For an independent data split
such as a new validation fold, start with a fresh estimator.

Rust accepts the previous model's arrays directly:

```rust
let first = options.fit(&x, &y)?;
let start = Some((first.weight_matrix(), first.intercept_vec()));
let next = options.with_alpha(1.1).fit_from(&x, &y, None, 0., start)?;
```

## Reproduce the step counts

Run `python benchmarks/logistic_refit.py` with the release wheel from
`e5145cee` and scikit-learn 1.10.0. The [recording](logistic-refit.jsonl)
uses the packaged Breast Cancer (455 train, 114 test, 30 features) and
Digits (1,437 train, 360 test, 64 features) datasets. Each split was
stratified with seed 638. Scaling used training rows only. Both L2 solvers
used `tol=1e-7`, up to 1,000 steps and one thread. Steps measure optimizer
work, not elapsed time. The [BenchAtlas timings](benchatlas-v4/README.md)
use cold starts.
