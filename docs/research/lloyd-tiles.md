# Ten centers, ten distances

[Explore the five cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=lloyd#results)
· [Wheel trials](lloyd-tiles.jsonl)
· [Native phases](lloyd-tiles-phases.jsonl)
· [Rejected kernel](lloyd-tiles-rejected.jsonl)

On MNIST pixels the new Rust K-means fit took **3.14 s instead of 5.42 s**
(42.1% less time). Predicting all 10,000 labels took **16.73 ms instead
of 24.57 ms** (31.9% less). Both beat the [15% target](https://github.com/dmoliveira/scikit-learn-in-rust/issues/628)
and improved in every round. Scikit-learn still took just **1.19 s and
6.12 ms**. All three builds assigned the same labels.

The [next comparison](lloyd-bounds.md) tests when the previous winner
can keep its label without evaluating every other center.

## Two datasets, five fixed cases

Each cell lists **previous Rust / new Rust / scikit-learn**. Fit and
response are medians of six round medians, in ms. Peak memory is the
highest sampled worker RSS in MiB. ARI is the adjusted Rand index
(higher is better); the single value applies to all three builds.

| Case · train / query | ARI ↑ | Fit ↓ | Response ↓ | Peak RSS ↓ |
|---|---:|---:|---:|---:|
| Digits seed 42 · 1,797 / 1,797 | 0.515027 | 7.857 / 6.156 / 3.680 | 0.310 / 0.221 / 0.153 | 64.6 / 64.8 / 130.3 |
| Digits seed 43 · 1,797 / 1,797 | 0.472154 | 4.743 / 3.232 / 2.388 | 0.279 / 0.209 / 0.150 | 64.5 / 64.6 / 130.1 |
| Digits seed 44 · 1,797 / 1,797 | 0.533373 | 5.527 / 3.621 / 2.497 | 0.249 / 0.164 / 0.128 | 65.3 / 65.5 / 130.0 |
| MNIST pixels · 60,000 / 10,000 | 0.403808 | 5,421.556 / 3,140.307 / 1,192.711 | 24.568 / 16.730 / 6.117 | 903.1 / 902.8 / 914.4 |
| MNIST PCA32 · 60,000 / 10,000 | 0.399322 | 207.099 / 132.806 / 98.150 | 1.161 / 0.710 / 0.540 | 99.1 / 98.3 / 161.5 |

All **25,391** output labels matched the [v3 recording](benchatlas-v3/report.md).
Center hashes, inertia and iteration counts matched exactly between
Rust wheels. All three engines took 26, 17, 23, 30 and 30 iterations
respectively. Relative inertia differences from scikit-learn stayed
below `6e-16`. Both MNIST cases reached the iteration limit.

The two speed columns divide previous Rust time by new Rust time,
with the range of the six paired ratios in parentheses. Wins count
rounds with strictly lower fit time, response time and peak RSS, in
that order. A win over the previous wheel does not imply a win over
scikit-learn.

| Case | Fit | Response | Wins vs previous Rust | Wins vs scikit-learn |
|---|---:|---:|---:|---:|
| Digits seed 42 | 1.28× (1.03–1.52) | 1.40× (1.22–1.66) | 6 / 6 / 3 | 0 / 0 / 6 |
| Digits seed 43 | 1.47× (1.34–1.92) | 1.33× (1.15–1.65) | 6 / 6 / 1 | 0 / 0 / 6 |
| Digits seed 44 | 1.53× (1.43–1.69) | 1.52× (1.45–1.61) | 6 / 6 / 3 | 0 / 0 / 6 |
| MNIST pixels | 1.73× (1.57–2.01) | 1.47× (1.25–2.60) | 6 / 6 / 4 | 0 / 0 / 6 |
| MNIST PCA32 | 1.56× (1.07–1.78) | 1.63× (1.33–1.78) | 6 / 6 / 3 | 0 / 1 / 6 |

The candidate won all 30 paired fits and responses against the previous
wheel. Peak RSS varied by less than 1 MiB between Rust builds in each
case. Even the previous pixel fit ranged from 3.57 to 6.23 s across
round medians. Compare within these pairs, not with the absolute times
in [the first dense Lloyd study](dense-lloyd.md).

## What changed in the inner loop?

The previous code packed centers eight at a time. With ten centers,
it evaluated sixteen distances per row. The [new scan](../../src/cluster/centroid.rs)
chooses 8, 10 or 12 lanes to minimize padding, preferring eight on a
tie. It still subtracts coordinates before squaring and accumulates
features in their original order. Padding repeats the final center;
strict comparisons keep the first equal distance. The packing budget
is 8 MiB regardless of row count. Small, strided and sparse inputs
retain their direct paths.

The [first attempt](lloyd-tiles-rejected.jsonl) was slower: assignment
on 4,096 × 784 values and ten centers rose from 9.72 to 10.81 ms.
The generated ARM64 loop moved partial sums out of vector registers
and back on every feature. Keeping distance accumulation in a separate
non-inlined function moved winner selection out of that loop.

Here are [native timings](lloyd-tiles-phases.jsonl) in ms for 4,096
rows: previous → selected, followed by new-build wins in four paired
rounds of five calls. Assignment excludes preparation and updates.
Prediction includes preparing the centers.

| Features | Centers | Assignment | Prediction | Update |
|---:|---:|---:|---:|---:|
| 32 | 7 | 0.1030 → 0.1080 (0/4) | 0.1229 → 0.1272 (0/4) | 0.0596 → 0.0590 (3/4) |
| 32 | 8 | 0.1026 → 0.1074 (0/4) | 0.1219 → 0.1269 (0/4) | 0.0597 → 0.0583 (4/4) |
| 32 | 9 | 0.2050 → 0.1256 (4/4) | 0.2234 → 0.1433 (4/4) | 0.0585 → 0.0583 (2/4) |
| 32 | 10 | 0.2053 → 0.1251 (4/4) | 0.2250 → 0.1420 (4/4) | 0.0581 → 0.0579 (2/4) |
| 784 | 7 | 2.4584 → 2.4568 (3/4) | 2.7722 → 2.8360 (1/4) | 0.4524 → 0.4234 (3/4) |
| 784 | 8 | 2.4536 → 2.4544 (3/4) | 2.7888 → 2.7714 (2/4) | 0.4220 → 0.4359 (1/4) |
| 784 | 9 | 4.9091 → 3.0042 (4/4) | 5.2550 → 3.3634 (4/4) | 0.4255 → 0.4349 (0/4) |
| 784 | 10 | 4.9127 → 3.0152 (4/4) | 5.2641 → 3.3303 (4/4) | 0.4366 → 0.4359 (2/4) |

At 32 features, seven and eight centers cost **4–5 µs extra** per
batch. A single-group shortcut and forced inlining did not consistently
remove that overhead. All five complete cases use ten centers, so their
gains cannot be extrapolated to those smaller groups.

[Native checks](../../src/cluster/centroid/study.rs) compare direct
distances and strided inputs, including one-ULP offsets near `1e12`.
Separate wheel checks replayed 108 K-means and MiniBatchKMeans fits
at each of one and four threads, with repeated rows, duplicated initial
centers, zero and non-unit weights, dense and CSR inputs, and subsequent
mini-batches. Labels, centers, distances, inertia and step counts agreed.

## Reproduce

Use the [v3 environment and data guide](benchatlas-v3/README.md).
Install the previous default-feature release wheel from `6f920fb3`
in `$OLD` and `cdec74de` in the active environment. The package source
diff is confined to the centroid scan and its tests. Apple M5 Pro,
macOS 26.4.1, rustc 1.100.1, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1,
scikit-learn 1.10.0, one thread per engine.

Digits uses all standardized rows for both fitting and assignment.
MNIST uses the official split and divides pixels by 255. Randomized
PCA fits on the training rows only. Its shared fit and two projections
took another 1,100.06 ms, excluded from K-means costs. Labels enter
only the ARI calculation. Each engine starts once from the same ten
sampled training rows without replacement.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets digits mnist --tol 1e-4 \
  --three-way --baseline "$OLD" --rounds 6 --repeats 3 \
  --old-revision 6f920fb38f0988e615e012b7caafa4351320a91c \
  --new-revision cdec74def34d547c9430d929c7c7d037f9ad0c78 \
  --verify-screen docs/research/benchatlas-v3/screen.jsonl --output lloyd.jsonl
```

Each pair reverses the engine order. The 90 workers each warmed up
once per phase, then timed three fresh fits and three full query
batches (540 calls, no warnings). Timings include Python calls and
input copies. RSS samples include the interpreter, inputs and model
during warm-up; short peaks can escape sampling.

For the native phases, use `cargo test --locked --release --lib --no-run`
at `dd9fee2a` and `cdec74de`. Supply the two executable paths below.
The last command reads the published wheel trials without datasets.

```sh
python benchmarks/benchatlas_lloyd_profile.py --old "$OLD_TEST" --new "$NEW_TEST" \
  --output phases.jsonl
python3 -S benchmarks/benchatlas_report.py docs/research/lloyd-tiles.jsonl \
  --csv lloyd.csv > lloyd.md
```
