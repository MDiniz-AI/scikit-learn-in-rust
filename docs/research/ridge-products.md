# Multi-output Ridge: forecasting 28 days of M5 sales

[Explore the results](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=ridge&case=m5-ridge#results)
· [Eight paired rounds](ridge-products.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/620)

On M5, the new Rust wheel trained **3.65× faster** than the previous
wheel and returned all 853,720 forecasts **2.63× faster**. Both gains
repeated in all eight rounds. Rust beat scikit-learn on fit and peak
memory in every round. Scikit-learn responded faster in seven of eight,
by 49 microseconds at the median.

## M5 results

Times are medians of eight round medians. Peak memory is the maximum
sample over all workers for that engine.

| Measure | Previous Rust | New Rust | scikit-learn |
|---|---:|---:|---:|
| WRMSSE ↓ | 0.749083 | 0.749083 | 0.749083 |
| Maximum error vs independent solve ↓ | 1.78e-11 | 3.02e-10 | 3.02e-10 |
| Fit · ms ↓ | 9.446 | 2.590 | 3.460 |
| Full response · ms ↓ | 2.394 | 0.912 | 0.863 |
| Peak worker RSS · MiB ↓ | 120.4 | 113.5 | 177.0 |

Within-round speedups over previous Rust ranged from **3.43× to 4.14×**
for fit and **1.69× to 2.71×** for response. The peak fell in all eight
rounds. Median memory above the pre-fit reading fell from 27.4 to
20.6 MiB, close to the size of the eliminated temporary.

The weekly control scored 0.869701. Changing the matrix products
changed WRMSSE by less than 5e-15. The earlier Rust predictions were
closer to the independent solve, but all three passed the 10⁻⁸ limit.
The largest change between Rust forecasts was 3.02e-10. The largest
new Rust / scikit-learn difference was 1.78e-13.

The [original v2 timing](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v2&case=m5-ridge#results)
was much slower even for the unmodified code. It motivated the
experiment. All speedups here use builds measured in the same run.

## Numerical controls

On Energy, both Rust builds returned byte-identical predictions for
all 768 buildings and both loads. The largest Rust error against the
independent solve was 9.45e-13. Times below are **microseconds**, in
the order previous Rust / new Rust / scikit-learn.

| Fold | Mean load RMSE ↓ | Fit µs | Full response µs |
|---|---:|---:|---:|
| 1 | 3.760723 | 17.69 / 15.85 / 199.96 | 1.69 / 1.69 / 26.69 |
| 2 | 3.887301 | 18.33 / 15.73 / 199.77 | 1.69 / 1.67 / 28.04 |
| 3 | 1.835323 | 19.65 / 17.94 / 196.96 | 1.40 / 1.46 / 28.69 |
| 4 | 5.781733 | 18.83 / 17.46 / 196.54 | 1.33 / 1.35 / 26.50 |
| 5 | 6.777532 | 19.92 / 17.42 / 198.94 | 1.42 / 1.35 / 28.48 |

Rust fit faster than before in 34 of 40 fold-round comparisons.
Responses were faster in 18, slower in 14 and tied in eight. These
tiny batches show no consistent response change.

`RidgeClassifier` shares the training path. A separate
[one-round check](ridge-products-classifiers.jsonl) on Fashion-MNIST,
CIFAR-10, all five ESC-50 folds and OGBN-Arxiv reproduced the previous
Rust labels on **70,603 queries**. The largest change in any class
margin was 9.73e-11, on Fashion-MNIST. This checks predictions only;
one round is insufficient to compare performance.

The [native tests](../../tests/ridge.rs) include a closed-form weighted
solution with 23 targets, a partial block, column-major responses, a
zero-weight extreme row and both intercept settings. A separate local
check compared 36 fitted models against SciPy pivoted QR on an augmented
system. The two wheels differed by at most 4.53e-14 across 1,464,426
predictions. That check also exercised pickle reloads and sparse queries.

## What changed

One training row describes a product at a store. `Ridge` learns 28
responses from 56 daily sales counts. All responses use the same
features and regularization, so one factorization serves all 28 days.
The [previous solver](tall-dense-ridge.md) already shared this factor.
It still allocated the entire centered target matrix, and 56 features
fell below the macOS threshold for the symmetric product.

The tall dense fit now centers and weights matching blocks of features
and targets. It accumulates the feature product `AᵀA` and cross-product
`AᵀB` before reusing the blocks. For M5, the temporary centered target
buffer shrank from 30,490 × 28 doubles (6.51 MiB) to 128 × 28 (28 KiB)
on macOS. This is one buffer, not a prediction of total process memory.
The binding still owns its inputs while running outside Python.

On macOS, Cholesky fits with at least 32 features use Accelerate for
the lower triangle of `AᵀA`. With at least eight responses, `AᵀB` also
uses Accelerate. The conditioning guard still sends weakly regularized
systems to the SVD. The portable implementation uses ndarray products.
Large row-major multi-output predictions now share the
[RidgeClassifier product](dense-ridge-response.md) on macOS. It requires
at least 256 rows, two outputs and 2²¹ scalar multiplications.
Changing the order of additions can change low bits.

## Splits and checks

The [M5 adapter](../../benchmarks/atlas/commerce.py) fits days 1830–1885
to days 1886–1913 and forecasts days 1914–1941 from days 1858–1913.
It computes the scales from history through day 1913 and the dollar
weights from the final 28 observed days. Scoring clips negative forecasts
to zero and aggregates all 30,490 store-item series to 42,840 series at
12 levels. Lower weighted root mean squared scaled error (WRMSSE) is
better. The weekly control repeats days 1907–1913 four times.

All three engines fit `alpha=1` with an unpenalized intercept. For the
independent check, NumPy solves the centered least-squares system with
an identity block appended to the features and zero rows appended to
the targets. The runner compares every **unclipped** prediction with
that solution, records the maximum absolute difference between the two
Rust builds and checks that each engine repeats its own output hash.
The limits were 10⁻⁸ maximum prediction error against the independent
solve and 10⁻¹⁰ change in M5 WRMSSE.

Five [Energy Efficiency](../../benchmarks/atlas/tabular.py) folds group
buildings by the first five design fields. Each fold standardizes its
eight features from training rows only and predicts heating and cooling.
These small cases check the portable path and the earlier
[dependent-column correction](https://github.com/dmoliveira/scikit-learn-in-rust/issues/593).
They are five splits of one dataset.

## Timing protocol

Apple M5 Pro, macOS 26.4.1, rustc 1.100.1, CPython 3.12.16,
NumPy 2.3.5, SciPy 1.18.1 and scikit-learn 1.10.0. Previous Rust
`57392bcf` has the same package sources as `main` at `c300e0bc`.
The candidate wheel was built at `0403547d`. The
[runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/aa19e553bf6dcb434457d63ea8889e54d5290d16/benchmarks)
checks the split, inputs, targets, truth and source against the v2 screen.

Each case runs in eight rounds, with a fresh process per engine and a
one-thread budget. Engine order reverses within each consecutive pair.
Each process warms up once per phase, then times five fresh fits and
five full-batch `predict` calls. Timings include the Python binding and
input copies. Shared preparation, startup, scoring and the independent
solve are outside the timers. Peak RSS is the largest worker sample
during either warm-up, including runtime, data and model. Sampling can
miss short allocations.

## A second change we dropped

Combining intercept addition and finite-value checks saved time in a
standalone loop with 16 or more outputs. We then measured the full
public response on M5 and on OGBN-Arxiv (48,603 queries, 40 classes).
The [decision rule](https://github.com/dmoliveira/scikit-learn-in-rust/issues/620#issuecomment-7885410535)
required at least 6/8 faster rounds and a median reduction of at least
3% on one workload, with no consistent regression on the other.

In this [separate eight-round run](ridge-output-check.jsonl),
`0403547d` is the baseline. The experimental wheel is
[`5b6a422e`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/5b6a422e1b5495d995fa55b940e363c8fb728268).
The two Rust wheels returned identical M5 forecasts and Arxiv labels
and margins. Times are full responses in milliseconds.

| Dataset | Separate passes | Combined passes | scikit-learn | Faster combined rounds |
|---|---:|---:|---:|---:|
| M5 | 1.182 | 1.203 | 1.109 | 4 / 8 |
| OGBN-Arxiv | 7.174 | 7.005 | 5.023 | 6 / 8 |

On M5 the median rose 1.74%. On Arxiv it fell only 2.36%. Neither
met the threshold, so the merged code keeps the separate passes.
The same M5 baseline took 0.912 ms in the first run and 1.182 ms in
the second. Compare engines within each run.

## Replay

Use the [v2 environment and wheel setup](benchatlas-v2/README.md#rerun-from-source)
with the two revisions above. The final report command works offline
with the standard library and the checked-in data.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets m5 energy \
  --three-way --baseline "$OLD" --check-ridge --rounds 8 --repeats 5 \
  --old-revision 57392bcf --new-revision 0403547d \
  --verify-screen docs/research/benchatlas-v2/screen.jsonl \
  --output target/ridge-products.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets fashion cifar esc arxiv \
  --three-way --baseline "$OLD" --check-ridge --rounds 1 --repeats 1 \
  --old-revision 57392bcf --new-revision 0403547d \
  --verify-screen docs/research/benchatlas-v2/screen.jsonl \
  --output target/ridge-products-classifiers.jsonl
python3 benchmarks/benchatlas_report.py docs/research/ridge-products.jsonl \
  --csv target/ridge-products.csv
```

To replay the discarded change, install `0403547d` at `$OLD` and
`5b6a422e` in the active environment. In the first command, update
both revision arguments, use `--datasets m5 arxiv` and choose a new
output path.
