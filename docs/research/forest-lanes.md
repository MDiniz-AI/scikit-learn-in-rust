# Extra Trees: what happens when one query reaches a leaf early?

[Nine holdouts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=lanes#results)
· [Installed-wheel trials](forest-lanes.jsonl)
· [Bike recheck](forest-lanes-bike.jsonl)
· [Native pilots](forest-lanes-pilots.jsonl)
· [Previous blocking study](extra-trees.md)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/673)

**Keep the eight-row walk.** It used less response CPU than previous
Rust in **51 of 54 pairs** and less than scikit-learn in **54 of 54**.
Elapsed time improved in 42 and 45 pairs respectively. The distinction
matters most on Bike: the new Rust wheel used less CPU in all six
rounds but finished sooner in just one.

On [Fraud](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=lanes&case=fraud-extra&vs=sklearn#results),
scoring 56,962 transactions took **76.84 ms**, down from 114.94 ms.
Scikit-learn took 120.25 ms and still ranked fraud better. All 188,456
Rust predictions and probabilities matched the previous build exactly.
This change targets prediction. The paired data show no consistent
training or memory advantage over previous Rust.

## Nine fixed holdouts

Each cost reads **previous Rust / new Rust / scikit-learn 1.10.0**.
Times are medians of six round medians. Response covers a whole query
batch. Peak RSS is the largest sample observed in any round. The two
Rust builds share one quality column. AP means average precision.

| Dataset · train / test | Metric | Rust / Python | Fit ms | Response ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Breast Cancer · 455 / 114 | ROC AUC ↑ | 0.998512 / 0.997024 | 6.311 / 7.145 / 54.910 | 0.209 / 0.143 / 2.912 | 64.3 / 64.2 / 118.4 |
| Concrete · 824 / 206 | RMSE ↓ | 5.234042 / 5.424042 | 41.835 / 37.343 / 59.287 | 0.568 / 0.445 / 3.391 | 64.9 / 66.1 / 120.0 |
| Bike · 13,903 / 3,476 | MAE ↓ | 71.515774 / 71.675632 | 479.598 / 465.820 / 338.172 | 11.530 / 30.971 / 11.000 | 88.4 / 92.1 / 166.2 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56490.403819 / 55111.230519 | 898.298 / 912.504 / 717.262 | 17.023 / 12.040 / 29.747 | 101.4 / 96.3 / 179.8 |
| Bank · 36,168 / 9,043 | AP ↑ | 0.428640 / 0.429022 | 860.694 / 946.641 / 1,055.144 | 26.870 / 18.222 / 37.902 | 111.8 / 112.6 / 176.8 |
| Fraud · 227,845 / 56,962 | AP ↑ | 0.785131 / 0.795105 | 2,690.576 / 2,548.803 / 6,148.535 | 114.940 / 76.843 / 120.248 | 227.6 / 226.8 / 268.1 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | 0.926774 / 0.929380 | 543.837 / 546.847 / 591.987 | 15.962 / 10.545 / 14.032 | 157.0 / 157.4 / 204.8 |
| ECG5000 · 500 / 4,500 | Macro F1 ↑ | 0.541781 / 0.558710 | 8.563 / 8.890 / 33.240 | 8.373 / 6.153 / 8.589 | 75.0 / 75.1 / 136.0 |
| OGBG-MolHIV · 32,901 / 4,113 | ROC AUC ↑ | 0.764042 / 0.757127 | 1,499.945 / 1,720.070 / 1,636.012 | 12.009 / 7.749 / 9.561 | 136.9 / 130.9 / 179.5 |

Rust led on four quality scores. Scikit-learn led on five. Equal
seeds do not give the two libraries identical fitted trees. Both Rust
builds matched the Rust output hashes from [v6](benchatlas-v6/README.md)
on all 85,489 queries. Scikit-learn also reproduced all its v6 hashes.

## Did the shorter CPU times translate into shorter waits?

CPU times use the same engine order as above. Each win column counts
strictly lower **fit elapsed / fit CPU / response elapsed / response CPU /
peak RSS** in six paired rounds. For example, Fraud won all six
responses on both clocks against each reference.

| Dataset | Fit CPU ms | Response CPU ms | Wins vs previous | Wins vs scikit-learn |
|---|---:|---:|---:|---:|
| Breast Cancer | 3.523 / 3.479 / 30.743 | 0.206 / 0.147 / 2.192 | 4 / 5 / 4 / 5 / 4 | 6 / 6 / 6 / 6 / 6 |
| Concrete | 30.783 / 31.205 / 48.679 | 0.548 / 0.433 / 3.121 | 5 / 3 / 4 / 5 / 1 | 6 / 6 / 6 / 6 / 6 |
| Bike | 307.859 / 305.335 / 285.025 | 7.360 / 5.983 / 8.668 | 4 / 5 / 1 / 6 / 2 | 2 / 0 / 1 / 6 / 6 |
| Housing | 871.105 / 868.034 / 683.182 | 15.783 / 11.584 / 29.152 | 4 / 2 / 5 / 5 / 5 | 1 / 0 / 6 / 6 / 6 |
| Bank | 832.850 / 852.665 / 922.273 | 24.539 / 17.366 / 37.234 | 3 / 3 / 6 / 6 / 2 | 4 / 5 / 6 / 6 / 6 |
| Fraud | 2,425.358 / 2,333.423 / 5,231.044 | 111.465 / 75.327 / 115.999 | 4 / 4 / 6 / 6 / 2 | 6 / 6 / 6 / 6 / 6 |
| HAR | 516.494 / 514.043 / 555.530 | 15.512 / 10.379 / 13.492 | 2 / 2 / 5 / 6 / 2 | 4 / 6 / 5 / 6 / 6 |
| ECG5000 | 8.014 / 8.290 / 31.773 | 7.294 / 5.803 / 8.233 | 2 / 1 / 5 / 6 / 2 | 5 / 6 / 5 / 6 / 6 |
| OGBG-MolHIV | 932.742 / 935.672 / 1,190.358 | 9.468 / 6.218 / 9.146 | 1 / 2 / 6 / 6 / 6 | 3 / 6 / 4 / 6 / 5 |
| All pairs |  |  | 29 / 27 / 42 / 51 / 26 | 37 / 41 / 45 / 54 / 53 |

The median across nine holdouts was **31.01% less response CPU** and
**31.58% less elapsed time** than previous Rust. Against scikit-learn
the corresponding savings were 36.22% and 37.43%. These are medians of
within-round savings, giving equal weight to each dataset. They differ
from ratios of the times in the first table.

For each round we calculate `100 × (1 − new / previous)` on the two
Rust wheels. Parentheses give the full range of the six percentages.
A negative saving means an increase. Fit CPU is a control: the patch
did not change the training algorithm.

| Dataset | Response elapsed | Response CPU | Fit CPU |
|---|---:|---:|---:|
| Breast Cancer | 31.18% (−11.58 to 58.58) | 28.72% (−10.68 to 57.14) | 2.03% (−14.03 to 5.23) |
| Concrete | 22.25% (−93.71 to 70.00) | 18.68% (−1.16 to 50.09) | 0.07% (−16.69 to 9.40) |
| Bike | −183.53% (−1218.25 to 42.91) | 16.15% (1.12 to 33.06) | 0.76% (−0.45 to 8.22) |
| Housing | 41.89% (−4.91 to 60.94) | 33.80% (−6.43 to 48.21) | −0.17% (−3.49 to 1.34) |
| Bank | 31.73% (12.48 to 36.22) | 31.01% (17.35 to 36.15) | 0.58% (−9.86 to 10.05) |
| Fraud | 31.58% (3.97 to 64.35) | 33.68% (28.40 to 36.74) | 7.48% (−1.96 to 13.58) |
| HAR | 32.74% (−272.66 to 44.03) | 32.32% (7.49 to 37.91) | −1.02% (−9.83 to 7.22) |
| ECG5000 | 30.63% (−12.35 to 82.07) | 22.03% (13.59 to 24.72) | −3.45% (−8.85 to 6.26) |
| OGBG-MolHIV | 46.44% (18.18 to 71.33) | 34.06% (29.67 to 37.36) | −0.75% (−2.08 to 1.49) |

### Replay the response comparisons

From the repository root, replay the archived response calls using only the
Python standard library:

```sh
python3 -S benchmarks/benchatlas_forest_lanes_replay.py docs/research/forest-lanes.jsonl
python3 -S -m unittest discover -s benchmarks -p 'test_benchatlas_forest_lanes_replay.py'
```

The replay recomputes medians from the individual elapsed and CPU calls,
checks reversal of engine order within each adjacent round pair, counts
strict wins (ties are not wins), and verifies the dataset-weighted median
response CPU savings. It includes Bike among the nine holdouts but excludes
the separate resident Bike experiment below. It checks archived arithmetic;
it does not fit models or measure performance on the current machine.

### Why recheck Bike?

One call took 132.45 ms elapsed but only 6.77 ms of CPU. We kept
that call in the main study. To check whether the elapsed slowdown
repeated without a new fit before each response, we kept one fitted
model per engine in separate processes. We replayed the same engine
order, warmed up once per turn and checked all **558** timed outputs.

| Bike, 31 calls per turn | Previous Rust | New Rust | Python | Wins vs previous | Wins vs Python |
|---|---:|---:|---:|---:|---:|
| Elapsed ms | 6.921 | 5.154 | 8.158 | 5/6 | 5/6 |
| CPU ms | 6.649 | 4.837 | 7.976 | 6/6 | 6/6 |

In this [resident recheck](forest-lanes-bike.jsonl), paired CPU savings
against previous Rust ranged from 25.02% to 31.58%. The elapsed savings
ranged from −13.58% to 37.93%. The elapsed slowdown did not repeat at
the median. Neither experiment isolates the cause of the long waits.

## How the paths differ

The [previous implementation](https://github.com/dmoliveira/scikit-learn-in-rust/blob/eb8a6a302ae8e0aab24a5fe547b1c62c5a865c66/src/tree/forest.rs#L125-L162)
walked four rows together. As soon as one reached a leaf, it finished
the other paths one at a time. For example, if one path took two steps
and three took sixteen, most of the work was serial.

The [candidate](https://github.com/dmoliveira/scikit-learn-in-rust/blob/eb5e23029a45687396da5f0bc35cdfddaebcce70/src/tree/forest.rs#L125-L166)
keeps eight node indices on the stack. Each finished row stays at its
leaf until the last path finishes. Each leaf contributes exactly once,
in the original tree order. The final incomplete group and strided
matrices still use scalar walks. There is no packed copy of the trees.
The 512-row blocks, float32 feature comparisons, missing-value routing
and saved models are the same.

## Is widening the group enough?

The [native pilots](forest-lanes-pilots.jsonl) compare implementations
inside one process per dataset. Every method had to match the original
Rust output on every call. The first pilot tried ten methods on Fraud,
HAR and Bank. It included replacing finished paths with new queries (`r`)
and converting branches to a temporary packed representation (`p`).
At eight rows, refilling reduced HAR CPU by 20.75% but increased Bank
CPU by 9.20%. Packing saved 1.54% to 8.95% CPU across those three cases,
including the cost of packing.

We took three methods to all nine datasets. `b4` reconstructs the
previous four-row walk. `b8` only widens the group. `m8` also lets
short paths wait for long ones. Each cell is the median of four
within-round savings relative to `b4`. Negative values mean a slowdown.

| Dataset | Nodes in 32 trees | `b8` CPU | `m8` CPU | `m8` elapsed |
|---|---:|---:|---:|---:|
| Breast Cancer | 3,606 | −25.74% | 22.88% | 23.32% |
| Concrete | 47,612 | 4.58% | 41.78% | 42.39% |
| Bike | 272,038 | 16.59% | 27.31% | 11.23% |
| Housing | 293,462 | 20.01% | 18.07% | 28.25% |
| Bank | 109,224 | 16.60% | 28.94% | 33.23% |
| Fraud | 17,696 | 2.70% | 36.94% | 70.85% |
| HAR | 42,016 | 16.03% | 36.62% | 48.44% |
| ECG5000 | 3,624 | 1.66% | 24.88% | 25.58% |
| OGBG-MolHIV | 24,024 | 29.44% | 33.40% | 30.43% |

`m8` beat `b4` on CPU in 36 of 36 pairs and elapsed time in 33.
The median of nine paired medians was 28.94% less CPU. Simply widening
the group cost 25.74% more CPU on Breast Cancer. These are kernel
measurements. They exclude the Python call, input copy and feature
validation. The measurements include output allocation and averaging.

The pilot records hold `[elapsed_ns, cpu_ns]` for each call. The
`forest` field gives total nodes, maximum depth and output width.
Each method ran once before timing, then three times per round on Fraud
and five times elsewhere. Method order reversed each round. The two
pilots contain 520 and 516 timed calls. Their SHA-256 is
`b045f59061a75deb0c3c1d2277370479cb65ed9ff321424dd80282dee1be2c91`.

## Reproduce the installed-wheel comparison

The main study used 162 fresh workers. We shuffled engine order and
reversed it in the next round. Each worker took RSS samples during a
warm-up, then timed two fits and two responses, 648 calls in total.
`process_time_ns` bracketed the elapsed interval. Imports, shared
preprocessing, memory sampling and scoring were outside these intervals.
The peak includes the interpreter, input and fitted model. Sampling can
miss brief peaks. No worker reported a warning.

SHA-256 of [the primary recording](forest-lanes.jsonl):
`14d7ff00572b34e1e78a802eef6e2456d809a8973dcf656b5ace5ccc00c23d1d`.
The [Bike recording](forest-lanes-bike.jsonl) has digest
`4aa0631b0ee568117315e269d4719d364d7ff7edd522792d062e7a16d63c8a0c`.

Use the [v6 build instructions](benchatlas-v6/README.md#measure-the-wheels)
and single-thread environment, including checked-hash Python bytecode.
Build the previous wheel at `eb8a6a30` and the candidate at `eb5e2302`.
The previous commit has the same tree as `fefeb9d6` on main. Only
`src/tree/forest.rs` and its tests differ. Use the
[recorder at the candidate revision](https://github.com/dmoliveira/scikit-learn-in-rust/tree/eb5e23029a45687396da5f0bc35cdfddaebcce70/benchmarks).

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets cancer concrete bike housing bank fraud har ecg mol --models extra \
  --tol 1e-4 --three-way --baseline "$OLD" --check-bytecode --rounds 6 --repeats 2 \
  --old-revision eb8a6a302ae8e0aab24a5fe547b1c62c5a865c66 \
  --new-revision eb5e23029a45687396da5f0bc35cdfddaebcce70 \
  --verify-screen docs/research/benchatlas-v6/screen.jsonl --output target/forest-lanes.jsonl
python3 -S benchmarks/benchatlas_report.py docs/research/forest-lanes.jsonl \
  --csv forest-lanes.csv > forest-lanes.md
```

For the Bike recheck, use the [response runner at `49ea8efb`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/49ea8efbde73db26b920f5fb6906c2d0812ad794/benchmarks/benchatlas_responses.py).
It verifies the newly built wheels against your own paired recording.

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas_responses.py "$ATLAS" \
  target/forest-lanes.jsonl --baseline "$OLD" --datasets bike \
  --repeats 31 --output target/forest-lanes-bike.jsonl
```

The Apple M5 Pro ran macOS 26.4.1, Python 3.12.16, NumPy 2.3.5,
SciPy 1.18.1 and rustc 1.100.1. All engines used seed 42, 32 trees
and maximum depth 16. Preprocessing used training rows only. HAR
uses the official participant split. ECG5000 uses the original beat
split, not a patient split. The molecular data use atom counts without
bonds. Bike and Fraud use chronological splits with boundary ties in
the later partition.
