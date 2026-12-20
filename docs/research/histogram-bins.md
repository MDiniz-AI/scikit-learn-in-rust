# How much does faster binning save in a full histogram fit?

[Explore seven holdouts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=bins#results)
· [Six paired rounds](histogram-bins.jsonl) · [Binning pilots](histogram-bins-pilots.jsonl)
· [Short fits](histogram-bins-confirm.jsonl) · [Resident classifiers](histogram-bins-responses.jsonl)
· [Resident regressors](histogram-bins-regressors.jsonl)
· [Earlier split search](histogram-scans.md)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/667)

**Decision: keep the existing implementation.** On Fraud, the candidate
Rust wheel used **7.39% less training CPU** at the
paired median. It used less CPU in all six rounds, but finished sooner
in only three. Scikit-learn still fit faster in all six. On Human
Activity Recognition (HAR) the new wheel used 1.48% more training CPU.
Response CPU increased on both HAR and Concrete in repeated checks.
We [withdrew the candidate](https://github.com/dmoliveira/scikit-learn-in-rust/commit/167cf1ed1fd890fc065de7310207e4fbc0e4ddb0)
rather than trade those regressions for a gain on one of the two
largest fit CPU gaps in [BenchAtlas v6](benchatlas-v6/README.md).

## Seven fixed workloads

Each timing and memory cell reads **previous Rust / candidate Rust /
scikit-learn 1.10.0**. Quality reads **both Rust builds / scikit-learn**.
Times are medians of six round medians. Response covers all queries in
the holdout. Peak RSS is the largest worker sample across all rounds.

| Dataset · train / test | Metric | Quality | Fit ms | Response ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Breast Cancer · 455 / 114 | ROC AUC ↑ | 0.996362 / 0.996362 | 6.102 / 6.753 / 18.865 | 0.084 / 0.092 / 0.554 | 63.6 / 64.0 / 127.9 |
| Concrete · 824 / 206 | RMSE ↓ | 5.477883 / 5.477883 | 4.448 / 4.347 / 18.813 | 0.304 / 0.346 / 0.748 | 63.6 / 63.6 / 128.0 |
| Bike · 13,903 / 3,476 | MAE ↓ | 74.225283 / 74.225283 | 39.872 / 41.066 / 44.914 | 0.634 / 0.671 / 2.791 | 66.6 / 66.8 / 129.1 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56578.521862 / 56578.521866 | 68.105 / 67.767 / 77.929 | 1.647 / 1.684 / 6.818 | 71.3 / 71.6 / 130.5 |
| Bank · 36,168 / 9,043 | AP ↑ | 0.460730 / 0.460730 | 2,111.975 / 1,007.382 / 1,446.861 | 3.366 / 3.951 / 34.973 | 105.1 / 105.6 / 153.4 |
| Fraud · 227,845 / 56,962 | AP ↑ | 0.722263 / 0.722263 | 3,234.111 / 3,238.752 / 2,069.515 | 31.700 / 42.827 / 50.189 | 234.4 / 231.6 / 283.0 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | 0.928265 / 0.927594 | 9,130.473 / 7,942.424 / 4,448.802 | 11.969 / 14.025 / 47.116 | 148.9 / 146.6 / 215.5 |

AP is average precision. All three engines reproduced their respective
v6 predictions. The two Rust wheels returned identical bytes for
157,730 probabilities and predictions on 76,876 queries. Scikit-learn’s
largest absolute probability difference from Rust was 0.18942 on HAR.

## When did the timings disagree?

Win counts compare new Rust with the named engine **in the same round**.
The five counts are **elapsed fit / CPU fit / elapsed response / CPU
response / peak RSS**. A tie earns no win. CPU time covers the same calls
as elapsed time, including input copies.

| Dataset | Fit CPU ms | Response CPU ms | Wins vs. previous Rust | Wins vs. scikit-learn |
|---|---:|---:|---:|---:|
| Breast Cancer | 6.008 / 6.230 / 18.299 | 0.096 / 0.097 / 0.529 | 2 / 1 / 0 / 2 / 1 | 6 / 6 / 6 / 6 / 6 |
| Concrete | 4.316 / 4.317 / 18.394 | 0.306 / 0.362 / 0.698 | 3 / 4 / 3 / 2 / 1 | 6 / 6 / 6 / 6 / 6 |
| Bike | 37.587 / 38.035 / 43.330 | 0.631 / 0.644 / 2.744 | 2 / 2 / 3 / 3 / 2 | 4 / 6 / 6 / 6 / 6 |
| Housing | 64.956 / 65.595 / 73.628 | 1.589 / 1.639 / 6.684 | 2 / 1 / 1 / 3 / 3 | 6 / 6 / 6 / 6 / 6 |
| Bank | 583.428 / 564.083 / 452.048 | 3.102 / 3.209 / 16.710 | 4 / 5 / 3 / 3 / 3 | 4 / 0 / 6 / 6 / 6 |
| Fraud | 2,061.457 / 1,917.655 / 1,235.796 | 26.465 / 26.962 / 40.594 | 3 / 6 / 1 / 1 / 4 | 0 / 0 / 4 / 6 / 6 |
| HAR | 5,519.787 / 5,552.052 / 3,725.323 | 11.709 / 12.908 / 45.496 | 3 / 1 / 0 / 1 / 3 | 2 / 0 / 5 / 6 / 6 |
| All pairs |  |  | 19 / 20 / 11 / 15 / 17 | 28 / 24 / 39 / 42 / 42 |

On Bank, Rust finished training before scikit-learn four times but used
more CPU all six times. On HAR, the median elapsed time fell by over a
second, yet the median of the six **paired** changes was slightly worse.
Host load varied substantially. Neither difference by itself identifies
what delayed the process.

Each cell below gives the median and range of the six within-round
savings `100 × (1 − new / previous)`. Negative values mean more time.

| Dataset | Elapsed fit saved | Fit CPU saved |
|---|---:|---:|
| Breast Cancer | −9.77% (−50.20 to 3.27) | −3.77% (−7.61 to 1.71) |
| Concrete | 2.31% (−68.66 to 18.18) | 1.34% (−6.16 to 5.54) |
| Bike | −8.48% (−64.02 to 1.85) | −0.79% (−2.58 to 1.40) |
| Housing | −3.32% (−9.84 to 52.54) | −3.02% (−8.96 to 5.41) |
| Bank | 12.86% (−28.27 to 58.53) | 1.79% (−0.47 to 4.16) |
| Fraud | 1.62% (−50.83 to 33.19) | 7.39% (2.60 to 10.55) |
| HAR | −0.36% (−63.73 to 34.43) | −1.48% (−4.25 to 0.53) |

## Did the short calls reproduce?

The [second recording](histogram-bins-confirm.jsonl) used eight new
rounds with five calls per phase instead of two. That is 96 fresh
workers and 960 timed calls. The same four workloads each changed by
less than 1% in paired median fit CPU. Concrete used **15.60% more
response CPU**, after 10.56% more in the first recording. The difference
between its two Rust response medians here is 29 microseconds per batch.

| Dataset · train / test | Metric | Quality | Fit ms | Response ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Breast Cancer · 455 / 114 | ROC AUC ↑ | 0.996362 / 0.996362 | 5.443 / 5.462 / 16.016 | 0.051 / 0.055 / 0.302 | 64.0 / 64.3 / 128.3 |
| Concrete · 824 / 206 | RMSE ↓ | 5.477883 / 5.477883 | 4.838 / 4.380 / 20.159 | 0.244 / 0.271 / 0.778 | 63.6 / 63.7 / 128.3 |
| Bike · 13,903 / 3,476 | MAE ↓ | 74.225283 / 74.225283 | 70.492 / 50.341 / 62.385 | 0.603 / 0.576 / 3.144 | 66.9 / 67.7 / 128.5 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56578.521862 / 56578.521866 | 91.447 / 80.684 / 98.666 | 1.824 / 1.667 / 8.430 | 71.8 / 71.9 / 131.1 |

| Dataset | Fit CPU ms | Response CPU ms | Wins vs. previous Rust | Wins vs. scikit-learn |
|---|---:|---:|---:|---:|
| Breast Cancer | 5.421 / 5.439 / 15.886 | 0.052 / 0.056 / 0.315 | 4 / 2 / 3 / 3 / 4 | 8 / 8 / 8 / 8 / 8 |
| Concrete | 4.280 / 4.304 / 18.909 | 0.244 / 0.273 / 0.750 | 7 / 6 / 2 / 2 / 5 | 8 / 8 / 8 / 8 / 8 |
| Bike | 38.305 / 38.179 / 44.547 | 0.601 / 0.577 / 2.760 | 4 / 4 / 4 / 5 / 2 | 4 / 8 / 7 / 8 / 8 |
| Housing | 67.207 / 66.965 / 78.694 | 1.609 / 1.611 / 6.767 | 6 / 3 / 4 / 4 / 4 | 7 / 8 / 8 / 8 / 8 |
| All pairs |  |  | 21 / 15 / 13 / 14 / 15 | 27 / 32 / 31 / 32 / 32 |

| Dataset | Elapsed fit saved | Fit CPU saved |
|---|---:|---:|
| Breast Cancer | 0.01% (−8.41 to 4.38) | −0.49% (−5.62 to 4.37) |
| Concrete | 4.81% (−10.41 to 46.62) | 0.80% (−5.74 to 3.78) |
| Bike | 1.20% (−558.39 to 87.29) | 0.15% (−6.22 to 3.04) |
| Housing | 17.08% (−10.64 to 58.01) | −0.20% (−3.11 to 3.62) |

## What if the models stay in memory?

We then fit once per engine and dataset and alternated full prediction
batches in the original six round orders. Each turn began with one
warm-up. Every output had to match its original hash. The four
[classifiers](histogram-bins-responses.jsonl) ran 13 calls per turn
(936 calls). A restart interrupted the run after Fraud. We retained the
three complete records and appended only HAR after checking both file
headers were identical. The three [regressors](histogram-bins-regressors.jsonl)
ran 31 calls per turn (1,674 calls) with an extended runner.

Times below still read previous Rust / candidate Rust / scikit-learn.
Paired savings and wins give **elapsed / CPU**. The six rounds reuse
each fitted model; they are not six independent fits.

| Dataset | Response ms | Response CPU ms | Saved vs. previous Rust | Wins vs. previous Rust | Wins vs. scikit-learn |
|---|---:|---:|---:|---:|---:|
| Breast Cancer | 0.0576 / 0.0580 / 0.4465 | 0.0585 / 0.0595 / 0.4485 | −1.39% / −1.72% | 1 / 1 | 6 / 6 |
| Bank | 3.1120 / 3.0222 / 16.4691 | 3.0345 / 2.9525 / 15.7155 | 2.54% / 3.12% | 4 / 5 | 6 / 6 |
| Fraud | 33.7083 / 36.8677 / 54.7313 | 26.7110 / 26.8370 / 41.1965 | −6.49% / −0.05% | 3 / 3 | 5 / 6 |
| HAR | 9.2097 / 9.4535 / 22.3924 | 9.1585 / 9.3945 / 21.9035 | −5.60% / −5.29% | 2 / 2 | 6 / 6 |
| Concrete | 0.2262 / 0.2372 / 0.7797 | 0.2275 / 0.2385 / 0.7435 | −3.17% / −3.36% | 3 / 3 | 6 / 6 |
| Bike | 0.6198 / 0.5457 / 5.8341 | 0.6015 / 0.5455 / 3.0615 | 12.29% / 8.97% | 5 / 5 | 6 / 6 |
| Housing | 2.3652 / 1.9619 / 8.4240 | 1.6540 / 1.6470 / 6.9960 | 3.69% / 1.33% | 5 / 4 | 6 / 6 |

Concrete split 3–3 on both clocks. HAR still used 5.29% more response
CPU after 9.75% more in fresh workers. On Fraud, the matched response
CPU difference shrank to 0.05%. Only training code changed. These are
differences between the two compiled wheels; the timings cannot establish
that cut estimation itself caused the response differences.

## What changed before the first tree?

The [candidate code](https://github.com/dmoliveira/scikit-learn-in-rust/blob/9fa43588fb3ee3c5fc8a83bab753bea90c97f3f1/src/ensemble/histogram/bins.rs) reads each
strided feature in training order into a reusable buffer of at most
400,000 doubles (3.06 MiB). A draw refers to a position in that
partition. Duplicate draws still count, and the code reads draws outside
the first block directly from the original matrix. Subsequent blocks
reuse the same buffer for assignment.

With at least 4,096 nonmissing draws, a short prefix can prove that the
feature has more distinct values than bins. Then only the two neighbors
of each requested percentile need to land in sorted order. The ranks
use **all** draws. An inconclusive prefix falls back to sorting. Exact
weighted CDFs still use sorted value–weight pairs. For 16 or more cuts,
the code looks up eight rows together, preserving the lower bin on
equality and keeping missing values separate.

The boundary checks covered 25,935,660 assignments, including NaNs,
infinities, held-out rows, reordered partitions and every cut count from
1 to 254. Independently calculated NumPy quartiles matched on reversed
weighted partitions of 200,001 and 400,013 rows. The native comparison
reproduced 288 fitted states, 2,790 trees and 7,479,875 leaf and stage
values, including 80 early stops and 96 fits with validation rows.

## What did the pilots miss?

The [six native pilots](histogram-bins-pilots.jsonl) cover 27
experiment/input combinations and 276 processes. Elapsed measurements
isolate binning. CPU measurements cover each child process, including
startup, loading, a warm-up, three or seven timed calls and output.
Each entry below is the median **whole-process CPU saving** over four
alternating rounds. These percentages do not measure a full fit.

| Change vs. pilot control | Fraud | HAR | Bank |
|---|---:|---:|---:|
| Sort sampled indices | −5.45% | −3.62% | −4.50% |
| Precompute order keys | 4.06% | 15.98% | −10.95% |
| Select ranks alone | 15.00% | 5.71% | −22.03% |
| Interleave lookups alone | 4.09% | 8.63% | −21.36% |
| Gather the column and select ranks (`select`) | 45.83% | 25.06% | 33.55% |
| Eight-row lookup vs. `select` | 10.96% | 4.92% | 8.91% |

The first five rows compare with the original binning implementation.
Gathering the column removed the large Bank penalty. The last step cost
7.55% more CPU on Breast Cancer. The full fits show why timing only the
new kernel would have overstated the gains, especially on HAR.

## Reproduce

Follow the [v6 build guide](benchatlas-v6/README.md#measure-the-wheels)
including the thread limits and checked-hash Python bytecode. Install
release wheels for `3893650b` and `9fa43588` under `$OLD` and `$NEW`.
All 45 wrapper sources matched. Only `src/ensemble/histogram/bins.rs`
changed in the library. Use the [recorder at `9fa43588`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/9fa43588fb3ee3c5fc8a83bab753bea90c97f3f1/benchmarks).

The host was an Apple M5 Pro running macOS 26.4.1 with Python 3.12.16,
NumPy 2.3.5, SciPy 1.18.1 and rustc 1.100.1. All engines used one
requested thread, seed 42, 40 stages, up to 15 leaves, 64 bins, L2
penalty 1 and no early stopping. Preprocessing used training rows only.
Engine order reversed every second round. Each of 126 fresh workers ran
one warm-up and two timed calls per phase, 504 calls on each clock with
no warnings. Peak RSS sampled during warm-up includes inputs, model,
temporary storage and interpreter. It can miss short peaks. Imports,
shared preparation, RSS sampling and scoring were outside the timers.

```sh
hist() {
  PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
    --models hist --tol 1e-4 --three-way --baseline "$OLD" --check-bytecode \
    --old-revision 3893650b09be9aa93ff59df17d67dd456ad26e6a \
    --new-revision 9fa43588fb3ee3c5fc8a83bab753bea90c97f3f1 \
    --verify-screen docs/research/benchatlas-v6/screen.jsonl "$@"
}
hist --datasets cancer concrete bike housing bank fraud har \
  --rounds 6 --repeats 2 --output target/bins.jsonl
hist --datasets cancer concrete bike housing \
  --rounds 8 --repeats 5 --output target/bins-short.jsonl
python3 -S benchmarks/benchatlas_report.py docs/research/histogram-bins.jsonl \
  --csv bins.csv > bins.md
PYTHONPATH="$NEW" python -B benchmarks/benchatlas_responses.py "$ATLAS" \
  docs/research/histogram-bins.jsonl --baseline "$OLD" \
  --datasets cancer bank fraud har --repeats 13 --output target/resident.jsonl
# Use the extended response runner at 1c4f6a61 for this command.
PYTHONPATH="$NEW" python -B benchmarks/benchatlas_responses.py "$ATLAS" \
  docs/research/histogram-bins.jsonl --baseline "$OLD" \
  --datasets concrete bike housing --repeats 31 --output target/regressors.jsonl
```

| Recording | SHA-256 |
|---|---|
| Six rounds | `cdb2e800afae4a7a3784ba2b092604e1bc92d94a0cc1933ab2999cc9b5b4aab6` |
| Short fits | `404aefc21ed64b66939ea0fb8dc5ea8e1d557d0ee55b9eb3fab79157e1db7e10` |
| Resident classifiers | `4a42235aeac25359b320a94728196ffc19b72fdb8a47c081bcf099b3cb08bf77` |
| Resident regressors | `5bcbd2f609342e6b3a1f75d8d0479891e1e07920cd60d6e3144d20fbf3de9ce4` |
| Binning pilots | `1142ec94242a6a609742e62480aa5840ac746d3f03d3fc8e14155c3a6213ec00` |
