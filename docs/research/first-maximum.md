# Choosing the first class with the highest score

[Explore Arxiv](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=maximum&case=arxiv-ridge_class&vs=sklearn#results)
· [Fresh workers](first-maximum.jsonl)
· [Resident models](first-maximum-resident.jsonl)
· [Scan pilot](first-maximum-pilot.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/706)

**Keep the contiguous scan.** It reduced the CPU time of predicting
48,603 Arxiv labels in all six rounds against previous Rust. The median
paired saving was **24.95%**, and **21.88%** with the models kept in
memory. Scikit-learn still won four of six Arxiv pairs in each study.
At ten classes the two Rust releases split the fresh CPU pairs evenly
on both Fashion-MNIST and CIFAR-10.

## What changed?

The previous loop tracked an index. To compare each new score it read
the winner again at that index. On contiguous rows the new loop keeps
both the winning value and index. Only a strictly greater score replaces
the winner. Equal scores keep the first label, including signed zeros.
An initial NaN still leaves index zero in place and a later NaN cannot
win. Reversed and strided views keep the previous logical-order scan.

The classifier still computes the same margin matrix. It makes the same
owned input copy before releasing the Python interpreter. The [query
blocking experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/682)
changes the wrapper separately.

## Whole public calls

Triples are **previous Rust / new Rust / scikit-learn 1.10.0** on one
Apple M5 Pro. Times are medians of the six round medians, in ms per
fit or per `predict` on the entire holdout. Peak RSS is the largest
worker sample over the fit and prediction warm-ups in MiB. The query
increase is the median of each worker's peak less its own pre-query
RSS. Reusing a page can keep that increase small even when the binding
allocates a large matrix.

| Dataset | Train / test | Accuracy ↑, all three | Fit | Predict | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 60,000 / 10,000 | 0.811200 | 248.717 / 295.780 / 351.993 | 5.701 / 6.148 / 5.541 | 924.20 / 924.09 / 1294.92 |
| CIFAR-10 | 50,000 / 10,000 | 0.407100 | 30.056 / 24.857 / 46.005 | 1.789 / 1.706 / 1.479 | 249.67 / 249.75 / 372.56 |
| OGBN-Arxiv | 90,941 / 48,603 | 0.468695 | 36.290 / 34.584 / 74.810 | 14.419 / 10.447 / 10.697 | 326.42 / 326.22 / 527.78 |

| Dataset | Fit CPU | Predict CPU | Query increase · MiB |
|---|---:|---:|---:|
| Fashion-MNIST | 243.091 / 287.931 / 345.168 | 5.590 / 5.974 / 5.420 | 60.13 / 60.15 / 0.05 |
| CIFAR-10 | 29.075 / 24.223 / 44.403 | 1.804 / 1.715 / 1.454 | 14.91 / 14.89 / 0.11 |
| OGBN-Arxiv | 35.633 / 33.736 / 72.872 | 14.006 / 10.138 / 10.220 | 0.36 / 0.22 / 0.05 |

All three engines returned identical labels on all 68,603 queries.
The two Rust builds agreed on all 2,144,120 margins and on separate
1- and 32-row checks. The largest absolute
margin difference from scikit-learn was 6.65 × 10⁻¹¹. We also checked
1,327,740 labels and 6,114,713 margins on 15 synthetic shape and
layout controls, including rows constructed to sit on class boundaries.

Fashion uses all 784 pixels and the official test images, with zero
exact test matches in training. CIFAR uses 8 × 8 RGB averages, the five
official training batches and the test batch. Arxiv uses the supplied
time split, 128 node features, 40 classes and no citation edges; the
29,799 validation rows are unused. Each `source` entry records the
revision, hashes and split. All three use `RidgeClassifier(alpha=1)`.

## Which differences repeated?

Each entry gives the median of `100 × (1 − new / reference)` for
prediction, the full range and strict wins. Negative means slower.
These are paired percentages, not the ratio of the two time medians.
For example, new Rust had a slightly lower median Arxiv CPU time than
scikit-learn but lost four paired comparisons.

| Fresh workers | Elapsed vs previous Rust | CPU vs previous Rust | CPU vs scikit-learn |
|---|---:|---:|---:|
| Fashion | 1.24% (−21.07 to 38.17) · 3/6 | 0.03% (−21.67 to 39.10) · 3/6 | −16.68% (−81.22 to 30.00) · 2/6 |
| CIFAR | 6.46% (−20.37 to 25.17) · 4/6 | −1.90% (−15.71 to 26.61) · 3/6 | −9.13% (−66.89 to 9.79) · 2/6 |
| Arxiv | 23.83% (20.10 to 30.45) · 6/6 | 24.95% (20.38 to 29.99) · 6/6 | −7.23% (−22.70 to 4.88) · 2/6 |

The training code did not change. Even so, paired Fashion fit CPU
varied from a 39.78% increase to a 26.89% decrease. To reduce the
time between engines we also kept three fitted models resident and
replayed the same order with one warm-up and nine timed responses per
turn. Each response was checked outside the timed interval.

| Resident models | Elapsed vs previous Rust | CPU vs previous Rust | CPU vs scikit-learn |
|---|---:|---:|---:|
| Fashion | 0.40% (−5.31 to 5.23) · 3/6 | 0.26% (−5.16 to 4.15) · 3/6 | −28.78% (−42.22 to −14.37) · 0/6 |
| CIFAR | 7.94% (−1.89 to 21.48) · 5/6 | 7.07% (−3.76 to 21.23) · 5/6 | 1.49% (−2.49 to 16.12) · 3/6 |
| Arxiv | 22.57% (9.61 to 26.23) · 6/6 | 21.88% (11.09 to 25.92) · 6/6 | −1.20% (−19.85 to 3.01) · 2/6 |

## The scan alone

The [pilot](first-maximum-pilot.jsonl) timed rows of precomputed scores
without multiplying matrices or calling Python. All four alternatives
matched the original index for each of 299,593 vectors of length zero
through six, plus their reversed and every-other-element views. The
alphabet included ±0, ±1, ±∞, NaN and the smallest positive subnormal.

For each width we tried random scores, frequent ties and a mixture of
constant, increasing and decreasing rows. Each pair of rounds reversed
the method order. Each `trials_ns` entry holds three elapsed times for
three scans apiece in the original method order. `kept` uses indexed
views, `iterator` uses the ndarray iterator, `contiguous` uses a slice,
and `tiny` special-cases two scores before using `kept`.

| Width | Indexed | Iterator | Contiguous | Two-score shortcut |
|---:|---:|---:|---:|---:|
| 1 | 0.0% | −308.1% | −0.1% | 0.0% |
| 2 | 16.8% | 8.2% | 16.4% | 56.1% |
| 10 | 46.0% | 45.1% | 58.4% | 52.3% |
| 40 | 67.1% | 78.5% | 79.0% | 67.2% |
| 128 | 71.1% | 83.6% | 83.7% | 71.2% |

The contiguous scan won all 18 pairs at each width above one, including
3, 4, 6, 20 and 1,024. The iterator lost every singleton pair. The
two-score shortcut won on its target width but fell behind the slice
on larger rows. The probe used up to 200,000 rows per width. Its
percentages describe the scan alone.

## Reproduction

Use the [v7 environment and thread limits](benchatlas-v7/README.md#measure-the-wheels).
Build default-feature release wheels in separate targets at
[`205ec901`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/205ec901da363573c84f3d9694371ede01794370)
and [`5817367c`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/5817367c0fcf82d55e126b6caa5964784cce9a21).
Install into `OLD` and `NEW` and use the latter checkout. Both have
the same Python sources. Set absolute paths, including `ATLAS`, the
verified dataset checkout. The six reversed rounds use 54 fresh
workers and 324 timed public calls, excluding warm-ups and sampling.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets fashion cifar arxiv --tol 1e-4 --three-way --check-bytecode \
  --rounds 6 --repeats 3 --baseline "$OLD" \
  --old-revision 205ec901da363573c84f3d9694371ede01794370 \
  --new-revision 5817367c0fcf82d55e126b6caa5964784cce9a21 \
  --verify-screen docs/research/benchatlas-v7/screen.jsonl --output target/maximum.jsonl
```

For the 486 additional predictions, use the [Ridge response runner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/92a66283b2450ab420a93ffbf575ccec4b9a7a4d/benchmarks/benchatlas_responses.py)
with the same installations and original checkout. Use only this
script from the query-blocking branch.

```sh
git show 92a66283b2450ab420a93ffbf575ccec4b9a7a4d:benchmarks/benchatlas_responses.py > target/responses.py
PYTHONPATH="$PYTHONPATH:$PWD/benchmarks" python -B target/responses.py \
  "$ATLAS" target/maximum.jsonl --baseline "$OLD" --datasets fashion cifar arxiv \
  --repeats 9 --output target/maximum-resident.jsonl
```

Regenerate the original table from the published file offline:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/first-maximum.jsonl \
  --csv maximum.csv > maximum.md
```

| File | SHA-256 |
|---|---|
| Fresh workers | `532fcdcf7addbb9bf74ec64c4be672bb3b69998be812fc00f3debe623390ea06` |
| CSV | `5b71a69a9b17ece1df5127a700000a41ca9def78567d31e203bfe948a39f68ef` |
| Resident models | `6abaa2df2ddaf0e42ee4f69656d1ce543dac1124123a2adaeaf5747beb1f07a7` |
| Pilot | `b2486a9c70563c32e0ea7bc35c758e48ac20b35beb638ca093dd19332ac7a271` |
