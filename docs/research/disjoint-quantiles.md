# Fitting one quantile per group

[Raw trials and checks](disjoint-quantiles.jsonl) · [Runner](../../benchmarks/benchatlas_quantiles.py)
· [Taxi split](benchatlas-v2/README.md#additional-dataset-nyc-yellow-taxi)

On 128 independent groups, `QuantileRegressor` fit in **0.21 ms**,
down from **32.46 ms** in the previous Rust wheel. Scikit-learn's
general linear program took **69.65 ms**. All three returned the same
4,096 predictions. The shortcut needs a specific design: disable the
intercept and let each row select at most one group.

On 707,156 New York taxi trips, predicting a median by pickup zone and
time reduced mean absolute error by **5.1%** compared with additive
Ridge. But the 99th percentile of absolute error rose by **2.12 minutes**.
This comparison changes both the features and the loss.

## What changed in the solver?

With a unit indicator, a row contributes to just one slope. The L1
penalty also separates by slope. The [native solver](../../src/linear_model/robust/quantile/indicator.rs)
groups row indices once and selects a weighted breakpoint in each
active group. An empty row contributes a fixed loss. Zero-weight rows
cannot affect the solution. This avoids repeatedly factoring an
active matrix as more groups enter the model.

```python
import numpy as np
from scipy.sparse import csr_matrix
from sklearn_rust import QuantileRegressor

group = np.array([0, 0, 0, 1, 1, 1])
X = csr_matrix((np.ones(6), (np.arange(6), group)), shape=(6, 2))
model = QuantileRegressor(quantile=.5, alpha=0., fit_intercept=False)
model.fit(X, np.array([3., 4., 90., 7., 8., 9.]))
np.testing.assert_array_equal(model.coef_, [4., 8.])
```

Dense and CSR fits check the dual bounds, column correlations and
primal–dual gap. An intercept, a non-unit entry or overlapping groups
on positive-weight rows use the general solver. So do fits that might
stop partway through a pivot sequence or fail the certificate.

At both one and four Rayon threads, 156 differential fits reproduced
the prior Rust coefficients, including 12 controls outside the shortcut.
On 144 independent designs, 1,537 uniquely determined slopes matched
HiGHS. Nine fits had distinct optimal predictions, differing by up to
1.33425. The largest objective discrepancy or dual gap was `1.56e-15`.
See the [native](../../tests/quantile.rs) and [Python](../../tests/test_robust.py)
checks for weights, penalties, ties and iteration limits.

## Same inputs, same objective

Each CSR column has 31 distinct signed responses drawn from a shifted
normal distribution. Every group has a unique median. We shuffled the
rows and predicted 4,096 group lookups per design. All 8,192 lookups
matched independent NumPy medians exactly for every engine. The
unpenalized mean pinball losses were 0.391191 and 0.394499 respectively.

Each triple is **previous Rust / new Rust / scikit-learn 1.10.0**.
Times are medians of six round medians. Peak is the highest sampled
worker RSS across both phases and all rounds.

| Groups · train rows | Fit ms ↓ | Response ms ↓ | Peak MiB ↓ |
|---|---:|---:|---:|
| 32 · 992 | 1.081 / 0.065 / 18.335 | 0.042 / 0.041 / 0.099 | 63.9 / 63.9 / 126.1 |
| 128 · 3,968 | 32.456 / 0.213 / 69.648 | 0.041 / 0.042 / 0.096 | 64.7 / 63.8 / 145.9 |

Ratios below divide the comparator time by the new time **within each
round**, then report the median and range. Wins count strictly lower
fit time, response time and peak RSS in six rounds.

| Groups | Comparator | Fit ratio (range) | Response ratio (range) | Wins: fit / response / RSS |
|---:|---|---:|---:|---:|
| 32 | Previous Rust | 16.6× (5.7–19.8) | 1.00× (0.33–1.16) | 6 / 2 / 4 |
| 128 | Previous Rust | 151.0× (112.7–208.9) | 1.01× (0.35–1.71) | 6 / 3 / 6 |
| 32 | scikit-learn | 286.3× (81.1–370.9) | 2.30× (0.65–3.00) | 6 / 4 / 6 |
| 128 | scikit-learn | 322.5× (277.7–1,007.5) | 2.21× (1.01–2.68) | 6 / 6 / 6 |

Prediction still uses the same sparse dot product. Its short timings
varied considerably. The fit ratios compare this specific shortcut
with a general solver on **two synthetic designs**.

## Taxi: smaller average errors, larger tail errors

We reused [the frozen Ridge inputs](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v5&case=taxi-ridge#results)
and all three original control scores. Training used 2,255,891 trips
completed before January 25, 2024. We excluded 673 trips still in
progress at the cutoff. The holdout covers January 25–31. Only pickup
information was available to the models.

The first fit uses one column per pickup zone. The second uses one
column per **zone × hour × weekday/weekend** cell seen in training.
Use its prediction for cells with at least 30 training trips. Otherwise
use the zone prediction (11,798 trips, including 476 in previously
unseen cells), then the global training median for an unseen zone (none).

For even group sizes, any value between the two middle durations
minimizes the absolute loss. On positive durations Rust chose the
lower endpoint. Both sets of raw model predictions matched independently
grouped lower order statistics, including zeros for unknown keys before
fallback. The original controls use the midpoint instead.

| Predictor | MAE ↓ | p90 absolute error ↓ | p99 absolute error ↓ |
|---|---:|---:|---:|
| Additive Ridge | 7.808419 | 13.732 | 36.963 |
| Zone midpoint | 7.640380 | 15.450 | 39.350 |
| Zone lower median | 7.640490 | 15.450 | 39.350 |
| Cell midpoint with fallback | 7.413559 | 14.850 | 39.070 |
| Cell lower median with fallback | 7.414034 | 14.850 | 39.083 |

All errors are in minutes. The original cell midpoint still had the
lowest MAE. Ridge had the smallest p90 and p99 errors.

The following measurements are for **separate new Rust workers**.
Neither encoding nor combining the two median predictions is timed.
They do not measure end-to-end service cost. We did not run the
previous solver or HiGHS on the large median designs.

| Component · columns | Fit ms (range) | Response ms (range) | Peak MiB |
|---|---:|---:|---:|
| Ridge · 291 | 49.43 (43.47–93.94) | 11.76 (8.43–13.53) | 342.7 |
| Zone · 260 | 134.50 (113.37–144.41) | 5.98 (5.37–9.50) | 309.4 |
| Cell · 8,889 | 140.81 (125.62–148.39) | 6.72 (5.75–11.21) | 283.7 |

The largest Taxi dual gap was `3.56e-15`; the largest constraint
violation was `6.01e-20`. The 71-case screen continues to use Ridge.

## Reproduce

Use the [v5 environment and wheel guide](benchatlas-v5/README.md#measure-the-wheels)
on the same host class (Apple M5 Pro). Build the releases at
[`58fdd635`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/58fdd63583d8acd680381343c1a6b5de8916e24d)
and [`2d5258ce`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/2d5258ce5465c8d5cb40759f0d58e57aa21c7e91).
Use separate installations `OLD` and `NEW`, with checked-hash bytecode.
From [runner `1cd5cd4d`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/1cd5cd4da5772e4bd14246348423fd7fac0cf847/benchmarks),
run the following. Omit `--atlas "$ATLAS"` for just the solver controls.

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas_quantiles.py \
  --atlas "$ATLAS" --baseline "$OLD" --rounds 6 --repeats 3 \
  --old-revision 58fdd63583d8acd680381343c1a6b5de8916e24d \
  --new-revision 2d5258ce5465c8d5cb40759f0d58e57aa21c7e91 \
  --output target/disjoint-quantiles.jsonl
```

One thread per engine, identical float64 buffers, each shuffled engine
order followed by its reverse. Each fresh worker sampled RSS during a
warm-up per phase, then timed three calls per phase. Sampling includes
the interpreter and inputs and can miss short peaks. All 54 workers
completed 324 timed calls. SciPy reported forwarding `threads=1` to
HiGHS in all 12 scikit-learn workers. No other warnings occurred.
The [recording](disjoint-quantiles.jsonl) SHA-256 is
`326793a9e2198587c92504948058da20c9c8a619d7a4d81ed56aac2218a56e81`.
