# When can K-means skip a center scan?

[Explore the five cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=bounds#results)
· [Six-round confirmation](lloyd-bounds-confirm.jsonl)
· [Earlier full-scan study](lloyd-tiles.md)

On 60,000 MNIST images, training took **1.73 s instead of 2.67 s**.
The new Rust build won all six fits and all six predictions against
the previous Rust wheel. Scikit-learn still trained in **0.97 s** and
returned the 10,000 labels in **5.03 ms**, compared with Rust’s **14.42 ms**.
All three builds agreed on all 25,391 assignments across the five cases.

## Five fixed cases

Each triple is **previous Rust / new Rust / scikit-learn 1.10.0**.
Times are medians of six round medians. Peak is the highest sampled
worker RSS. All three engines have the same adjusted Rand index (ARI).

| Case · train / query | ARI ↑ | Fit ms ↓ | Response ms ↓ | Peak MiB ↓ |
|---|---:|---:|---:|---:|
| Digits 42 · 1,797 / 1,797 | 0.515027 | 5.514 / 5.672 / 3.977 | 0.238 / 0.222 / 0.169 | 70.9 / 71.0 / 130.6 |
| Digits 43 · 1,797 / 1,797 | 0.472154 | 3.820 / 3.891 / 2.688 | 0.224 / 0.225 / 0.173 | 70.3 / 70.2 / 130.9 |
| Digits 44 · 1,797 / 1,797 | 0.533373 | 5.436 / 5.323 / 4.028 | 0.249 / 0.226 / 0.268 | 70.1 / 70.8 / 130.7 |
| MNIST pixels · 60,000 / 10,000 | 0.403808 | 2,665.121 / 1,733.608 / 971.977 | 15.424 / 14.417 / 5.027 | 907.9 / 908.0 / 916.4 |
| MNIST PCA32 · 60,000 / 10,000 | 0.399322 | 100.658 / 100.566 / 69.928 | 0.580 / 0.527 / 0.346 | 103.8 / 104.2 / 161.3 |

Savings below are the median of `1 − new / previous` within rounds,
so they can differ from comparing the two medians above. Parentheses
give the range of previous/new timing ratios. Wins count strictly lower
**fit / response / peak RSS** in six rounds.

| Case | Fit saving | Response saving | Wins vs previous | Wins vs scikit-learn |
|---|---:|---:|---:|---:|
| Digits 42 | −0.1% (0.92–1.06×) | 6.1% (0.91–1.32×) | 2 / 4 / 0 | 0 / 1 / 6 |
| Digits 43 | −2.7% (0.96–1.05×) | 1.2% (0.78–1.15×) | 1 / 3 / 3 | 0 / 0 / 6 |
| Digits 44 | 4.9% (1.01–1.11×) | 8.1% (0.89–1.27×) | 6 / 4 / 1 | 1 / 3 / 6 |
| MNIST pixels | 36.3% (1.30–1.84×) | 7.5% (1.02–1.19×) | 6 / 6 / 3 | 0 / 0 / 6 |
| MNIST PCA32 | 4.2% (0.91–1.40×) | 9.2% (0.90–1.56×) | 4 / 4 / 3 | 0 / 0 / 6 |

Only the pixel case used distance bounds. It cleared the [15% fit target](https://github.com/dmoliveira/scikit-learn-in-rust/issues/642)
in every pair. The previous wheel’s individual pixel fits varied from
2.44 to 3.87 s. Digits seed 43 took longer to fit in five pairs, by
0.071 ms between medians. PCA32 fit times were nearly tied. Neither
control supports a general training speedup. Peak RSS differed by less
than 1 MiB between Rust builds in every case.

## Keeping the exact assignment

[Lloyd’s update](../../src/cluster/centroid.rs) still needs the winning
distance for every row: inertia and empty-cluster repair depend on it.
The [bound](../../src/cluster/centroid/bounds.rs) saves comparisons with
other centers. A full scan records the runner-up distance. After the
centers move, subtracting the largest movement gives a lower bound on
how close any rival can be. The code refreshes the previous winner’s
distance for four rows at a time, adding squared differences in feature
order. Only a strict separation after allowing for rounding and
underflow skips the scan. Ties, uncertain comparisons and nonfinite
bounds fall back to scanning. Padded lanes can only weaken the bound.

The workspace costs one `f64` per row (469 KiB for MNIST). It starts
on the third update if another iteration is possible, with at least
512 rows, 256 features and eight centers. Center packing is capped at
8 MiB. Subsets, sparse or strided inputs and mini-batch updates keep
their ordinary paths. Full unweighted dense updates count and sum rows
in one pass. Prediction never needs the training bounds.

Both Rust builds produced identical centers, inertia, labels and step
counts: 26, 17 and 23 on Digits, 30 on each MNIST case. At one thread
and again at four, separate differential checks matched 192 fits and two
overflow errors, including 15,450 query labels. The [native checks](../../src/cluster/centroid/study.rs)
include strided inputs, zero weights, duplicate centers, empty-cluster
repair, near ties and extreme scales.

## Why the first version changed

| Wheel comparison with previous Rust | Pixel fit saving | Pixel response saving | PCA32 fit saving |
|---|---:|---:|---:|
| [Bounds only · 6 rounds](lloyd-bounds.jsonl) | 33.8% | −7.7% | −14.7% |
| [Same wheels · 8 rounds](lloyd-bounds-repeat.jsonl) | 34.8% | −11.1% | 1.2% |
| [Single-pass validation · 6 rounds](lloyd-bounds-finite.jsonl) | 37.8% | 5.6% | −5.1% |
| [Plus unweighted update · 6 rounds](lloyd-bounds-confirm.jsonl) | 36.3% | 7.5% | 4.2% |

These are separate experiments. The eight-round diagnostic retains
its original `pandas: null` header: the distribution metadata was
missing, though the runtime imported pandas 2.2.3. The vision loaders
do not require pandas. The last two comparisons used restored metadata.

- In the [pixel pilots](lloyd-bounds-pilots.jsonl), both a [single-row
  refresh](lloyd-bounds-single.jsonl) and a [four-row refresh](lloyd-bounds-early.jsonl)
  helped. On synthetic data the early four-row version lost all four
  three-step fits at 784 features. [Delaying the bounds](lloyd-bounds-phases.jsonl)
  avoided building them for already stable partitions.
- Pixel response lost all eight diagnostic pairs. Every dense center
  distance visits every coordinate, so a nonfinite input cannot have
  a finite winner. Checking the accumulated distances first and
  rescanning on failure preserves the distinction between a bad input
  and overflow. This won [30 of 32 native prediction pairs](lloyd-bounds-predict.jsonl).
  In the following wheel study, pixel response split 3–3 and PCA32
  lost all six fits.
- [Removing only the multiplication by one](lloyd-bounds-add.jsonl)
  won 7 of 16 unweighted update pairs. [Counting and summing together](lloyd-bounds-updates.jsonl)
  won 13 of 16. The [final native checks](lloyd-bounds-native.jsonl)
  won 31 of 32 predictions, but only 13 of 32 fixed-center scans and
  10 of 32 weighted updates. The main benefit comes from avoiding scans.

## Reproduce

Use the [v4 environment](benchatlas-v4/README.md#measure-the-wheels)
with default release wheels from `cbd2e6d81b8f6143717f1450ff93f23d01e6525b`
in `$OLD` and `dcbe2da8d3a1f240ddb343bac1ef03b85fea4182` in the active
environment. Run from the latter checkout with `$ATLAS` pointing to
the verified BenchAtlas inputs. Both wheels used the same Python sources.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets digits mnist --tol 1e-4 \
  --three-way --baseline "$OLD" --rounds 6 --repeats 3 \
  --old-revision cbd2e6d81b8f6143717f1450ff93f23d01e6525b \
  --new-revision dcbe2da8d3a1f240ddb343bac1ef03b85fea4182 \
  --verify-screen docs/research/benchatlas-v4/screen.jsonl --output lloyd.jsonl
python3 -S benchmarks/benchatlas_report.py lloyd.jsonl --csv lloyd.csv > lloyd.md
```

Apple M5 Pro, macOS 26.4.1, one thread per engine. Digits fits and
assigns the same standardized examples. MNIST uses the official split
with pixels divided by 255. Shared train-only PCA and the two transforms
took another 672.54 ms, excluded from the timings. All three engines
started from the same ten sampled rows with one initialization and a
30-step cap. Labels were used only to compute ARI. Each pair reversed
the engine order. The 90 workers warmed up both phases with RSS
sampling, then timed three fresh fits and three full responses each
(540 calls, no warnings). RSS includes runtime, inputs, models and
temporary copies. Brief peaks can escape sampling.

For the [native profiler](../../benchmarks/benchatlas_lloyd_profile.py),
pass release library test binaries as `--old` and `--new`, plus a fresh
`--output`. Use `--iterations` for complete runs, `--updates` for
unweighted updates or neither for fixed-center phases. The update
comparison uses `c477924b` and `dcbe2da8`; both run five timed calls
after warm-up in four reversed-order rounds.
