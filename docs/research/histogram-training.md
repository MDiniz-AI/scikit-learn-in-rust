# Histogram boosting: update training scores from the leaves

[Explore the seven holdouts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=histogram#results)
· [Six rounds](histogram-training.jsonl)
· [Eight-round recheck](histogram-training-confirm.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/626)

On the five datasets where scikit-learn trained faster in
[BenchAtlas v3](benchatlas-v3/report.md), the new Rust wheel saved
**11.7% of fit time** at the median compared with the previous wheel.
It won 20 of 30 fit pairs. The strongest result was California Housing:
81.82 → 58.99 ms, faster in all six rounds. Bank and HAR each split 3–3.
Scikit-learn still won all 30 fits on these five datasets.

The two Rust wheels returned exactly the same **157,730 values on
76,876 queries**. Against scikit-learn, Rust responded faster and had
lower peak worker memory in all 42 comparisons. The new wheel did not
consistently improve either measure over previous Rust.

## Seven fixed workloads

Cost columns read **previous Rust / new Rust / scikit-learn**.
Quality shows **both Rust builds / scikit-learn** at six decimals.
Each response is a full batch of predictions or class probabilities.
Times are medians of six round medians. RSS is the highest sample.

| Dataset · train / test | Metric | Quality | Fit ms | Response ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Breast Cancer · 455 / 114 | ROC AUC ↑ | 0.996362 / 0.996362 | 4.751 / 4.194 / 11.800 | 0.050 / 0.056 / 0.242 | 62.0 / 61.8 / 127.4 |
| Concrete · 824 / 206 | RMSE ↓ | 5.477883 / 5.477883 | 3.854 / 2.870 / 10.139 | 0.180 / 0.184 / 0.300 | 61.5 / 61.7 / 127.4 |
| Bike · 13,903 / 3,476 | MAE ↓ | 74.225283 / 74.225283 | 48.114 / 42.490 / 23.918 | 0.335 / 0.291 / 1.326 | 64.3 / 64.8 / 127.8 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56578.521862 / 56578.521866 | 81.816 / 58.992 / 48.051 | 1.021 / 1.026 / 5.222 | 67.9 / 66.4 / 130.1 |
| Bank · 36,168 / 9,043 | AP ↑ | 0.460730 / 0.460730 | 620.873 / 609.456 / 341.595 | 2.096 / 2.329 / 12.106 | 105.5 / 103.4 / 154.3 |
| Fraud · 227,845 / 56,962 | AP ↑ | 0.722263 / 0.722263 | 1,314.688 / 1,149.244 / 729.450 | 17.599 / 16.967 / 27.501 | 233.7 / 232.9 / 283.3 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | 0.928265 / 0.927594 | 5,645.460 / 5,490.321 / 3,705.198 | 12.023 / 11.824 / 41.634 | 157.6 / 157.3 / 214.8 |

AP is average precision. Each engine reproduced its own v3 outputs.
Equal rounded scores across libraries can hide different probabilities:
the largest absolute difference on Breast Cancer was 0.01745. On Human
Activity Recognition (HAR) it was 0.18942. The Housing RMSE difference
was less than 0.000004.

### How often did each change repeat?

Ratios divide the previous Rust median by the new one. Parentheses give
the smallest and largest within-round ratios. The last two columns count
rounds where new Rust had lower fit time / response time / peak RSS.

| Dataset | Fit ratio | Response ratio | vs previous Rust · of 6 | vs scikit-learn · of 6 |
|---|---:|---:|---:|---:|
| Breast Cancer | 1.13× (0.96–1.17) | 0.89× (0.62–6.97) | 4 / 2 / 4 | 6 / 6 / 6 |
| Concrete | 1.34× (1.15–1.72) | 0.98× (0.67–1.21) | 6 / 3 / 3 | 6 / 6 / 6 |
| Bike | 1.13× (0.91–1.19) | 1.15× (0.79–1.63) | 4 / 3 / 3 | 0 / 6 / 6 |
| Housing | 1.39× (1.25–1.54) | 0.99× (0.91–1.27) | 6 / 4 / 5 | 0 / 6 / 6 |
| Bank | 1.02× (0.83–1.47) | 0.90× (0.82–1.35) | 3 / 1 / 3 | 0 / 6 / 6 |
| Fraud | 1.14× (0.74–1.25) | 1.04× (0.81–1.16) | 4 / 3 / 4 | 0 / 6 / 6 |
| HAR | 1.03× (0.93–1.14) | 1.02× (0.90–1.20) | 3 / 3 / 3 | 0 / 6 / 6 |

### Rechecking response time

The prediction code did not change, yet Bank responded more slowly in
five of six pairs and Breast Cancer in four. We repeated these cases,
Concrete and the two medium-sized regression fits with **eight rounds
and five calls per phase**. This second run uses the same wheels. It
stays separate from the seven-case result.

| Dataset | Fit ms · old / new / sklearn | Response ms · old / new / sklearn | Peak RSS MiB · old / new / sklearn | Rust wins vs previous · of 8 |
|---|---:|---:|---:|---:|
| Breast Cancer | 4.621 / 4.430 / 12.537 | 0.0355 / 0.0363 / 0.1982 | 61.9 / 61.9 / 128.1 | 6 / 1 / 2 |
| Concrete | 5.796 / 4.279 / 17.227 | 0.203 / 0.174 / 0.419 | 62.1 / 62.1 / 128.1 | 8 / 5 / 3 |
| Bike | 63.087 / 53.944 / 31.654 | 0.405 / 0.365 / 1.763 | 66.1 / 65.8 / 129.5 | 8 / 5 / 6 |
| Housing | 89.166 / 72.688 / 52.621 | 1.080 / 1.164 / 5.460 | 68.6 / 69.5 / 130.7 | 7 / 3 / 3 |
| Bank | 550.326 / 518.231 / 285.558 | 1.654 / 1.799 / 11.069 | 105.7 / 105.5 / 152.8 | 7 / 5 / 4 |

New Rust won 36 of 40 fits. Bank's median response was still 0.145 ms
slower, though new Rust won five response pairs. Breast Cancer lost seven
pairs, with a median difference of 0.77 microseconds. Housing lost five,
by 0.085 ms at the median. The spread within and between runs limits
what we can attribute to the build. No prediction speedup is claimed.

## What changed

The [tree grower](../../src/ensemble/histogram/tree.rs) already groups
training rows by leaf. It now applies each leaf's step directly to those
rows, including leaves that still had candidate splits when the leaf
budget ran out. Only the validation rows need a separate traversal.
The [training loop](../../src/ensemble/histogram.rs) computes all class
derivatives before the first tree in a stage, so these updates cannot
change another class's derivatives. The histogram sums keep their
original order.

The [native regression test](../../tests/histogram_boosting.rs) rebuilds
weighted multiclass loss from each stage's routed probabilities with
missing and infinite features, sampled columns and three leaf limits.
A separate local differential check compared 144 fits, 1,842 trees,
4,978,803 leaf assignments, stage outputs and fitted diagnostics.
It included 48 fits with validation rows and 42 early stops. The
serialized comparison streams were identical.

We also tested interleaving bins in groups of four bytes to reduce
scattered reads. In four reversed-order native rounds at 16 stages it
gave only 1.003× median fit speed relative to the partition change,
and 0.929× on HAR. We dropped that layout. Histogram searches still
dominate the larger fits.

## Reproduce

The [v3 data and build guide](benchatlas-v3/README.md) describes the
prepared splits, training-only transforms and pinned packages. Use the
[runner at `dd9fee2a`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/dd9fee2a9c3bc73da311f18072a16667ac429072/benchmarks).
Install separate default-feature release wheels: previous Rust
`6f920fb38f0988e615e012b7caafa4351320a91c` in `$OLD` (same package
sources as `dd9fee2a`), and `8b5621eecae17539fa041abc44edc6f186c07a5a`
in the active environment. The recordings include the native binary,
runner, input and output hashes.

Apple M5 Pro, macOS 26.4.1, rustc 1.100.1, Python 3.12.16, NumPy 2.3.5,
SciPy 1.18.1 and scikit-learn 1.10.0. Each engine has one requested
thread, 40 stages, at most 15 leaves, 64 bins, L2 penalty 1, seed 42
and no early stopping. Engine order reverses within consecutive pairs
of rounds. The primary run used 126 fresh processes and 504 timed calls;
the recheck used 120 and 1,200. Both finished without warnings.

Each worker warms up once per phase. Peak RSS includes runtime, data
and model during warm-up; sampling can miss short peaks. Timings include
Python calls and input copies, excluding startup, shared preprocessing
and scoring. Each case has equal weight in the median time saving,
`1 − new fit / old fit`. Repeated timings do not add independent datasets.

```sh
run_hist() {
  python benchmarks/benchatlas.py "$ATLAS" --models hist --tol 1e-4 \
    --three-way --baseline "$OLD" \
    --old-revision 6f920fb38f0988e615e012b7caafa4351320a91c \
    --new-revision 8b5621eecae17539fa041abc44edc6f186c07a5a \
    --verify-screen docs/research/benchatlas-v3/screen.jsonl "$@"
}
run_hist --datasets cancer concrete bike housing bank fraud har \
  --rounds 6 --repeats 2 --output primary.jsonl
run_hist --datasets cancer concrete bike housing bank \
  --rounds 8 --repeats 5 --output recheck.jsonl
```

To inspect either recording without the datasets or wheels:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/histogram-training.jsonl \
  --csv histogram.csv > histogram.md
python3 -S benchmarks/benchatlas_report.py docs/research/histogram-training-confirm.jsonl
```
