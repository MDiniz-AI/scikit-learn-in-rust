# Where dense K-means spends a Lloyd step

On a wide dense row, Lloyd's nearest-center search used to walk the same
row separately for every center. The new path packs groups of eight
centers so it can load a coordinate once and accumulate eight distances.
Each distance still sums squared coordinate differences in feature order.
Equal distances keep the first center, including in the final, partial
group. Packed centers use at most 8 MiB of scratch. Center updates sum
the same rows in the same order, using a contiguous slice on wide,
row-major inputs.

## Held-out results

In [four paired rounds](dense-lloyd-benchatlas.jsonl) on the same Apple
M5 Pro, the pixel fit improved **3.23×** and full-batch response improved
**2.17×**. Individual pixel fit ratios were 2.38× to 4.28×. Triples read
previous Rust (`3bc462cc`) / new Rust (`903ff112`) / scikit-learn 1.10.0.
Times are medians of round medians; memory is the maximum sampled worker
RSS.

| Case | Adjusted Rand index | Fit, ms | Response, ms | Peak RSS, MiB |
|---|---:|---:|---:|---:|
| MNIST pixels | .403808 / .403808 / .403808 | 20,303.59 / 6,279.29 / 1,789.65 | 70.62 / 32.55 / 11.69 | 901.5 / 906.2 / 912.8 |
| MNIST PCA32 | .399322 / .399322 / .399322 | 365.97 / 247.62 / 108.62 | 1.57 / 1.40 / .62 | 97.3 / 97.3 / 161.4 |

Both Rust builds agreed on every held-out assignment, center, inertia
and stopping iteration in the two MNIST cases and all three Digits
seeds. The input hashes match the original BenchAtlas screen. The PCA
fit and transforms took 2,067 ms once, outside the estimator clocks, and
test reconstruction MSE was .016828. The pixel and PCA rows are
separate workloads.

## Replay the phase profile

The profile uses 4,096 rows at 32 and 784 features, with 7, 8, 9 and 10
centers. It times center validation and preparation, the nearest-center
scan on prepared centers, weighted center updates, and full prediction
separately. The fixture includes duplicate rows, an equidistant row with
zero weight, and one duplicate initial center that leaves a cluster
empty. The ordinary unit test checks each nearest-center distance and
assignment against a scalar calculation, and compares centers, weights,
inertia and iteration count with the strided path.

[Four paired profile rounds](dense-lloyd-phases.jsonl) on an Apple M5 Pro,
with five timed calls per phase and one thread. Each value is the median
of the round medians, in milliseconds:

| Features · centers | Prepare previous → packed | Assign previous → packed | Update previous → packed | Full prediction previous → packed |
|---|---:|---:|---:|---:|
| 32 · 10 | 0.0001 → 0.0004 | 0.513 → 0.480 | 0.346 → 0.153 | 1.235 → 0.580 |
| 784 · 10 | 0.0016 → 0.0069 | 33.129 → 12.736 | 11.018 → 1.218 | 31.269 → 14.550 |

The [follow-up on nine and ten centers](lloyd-tiles.md) measures the
cost of padding the last group and compares a different packing width.

At 784 features and 10 centers, nearest-center assignment was the largest
phase in both builds. The packed scan was 1.82× to 2.74× faster across
pairs. At 32 features and nine centers, adding the second group actually
raised assignment time from 0.476 to 0.516 ms; center updates still fell
from 0.343 to 0.151 ms. The file also includes the seven- and eight-center
controls and the separate timings for every call.

Build the release unit-test executable in each checkout (`f92a69a2`
contains the profile on the previous kernel, `903ff112` adds the packed
kernel). `cargo test --locked --release --lib --no-run` prints the
executable path. Set `OLD_TEST` and `NEW_TEST` to those executables.

```sh
python benchmarks/benchatlas_lloyd_profile.py --old "$OLD_TEST" --new "$NEW_TEST" \
  --output target/lloyd-phases.jsonl
```

## Replay the held-out results

Regenerate the tables without loading the datasets:

```sh
python3 benchmarks/benchatlas_report.py docs/research/dense-lloyd-benchatlas.jsonl \
  --old 3bc462cc --new 903ff112 --csv dense-lloyd.csv
```

Use release wheels and the [pinned BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
with [the pinned dependencies and data](benchatlas-746357ff/README.md#measure-again).
Install the previous wheel in `$OLD`; the new wheel goes in the active
environment. Initial centers are the same ten training rows for all
engines. The fit budget is one start and 30 iterations. Digits uses
the original full-set clustering control; the labels are used only
to compute adjusted Rand index.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets mnist digits --tol 1e-4 \
  --baseline "$OLD" --three-way --rounds 4 --repeats 2 --output target/dense-lloyd.jsonl
```
