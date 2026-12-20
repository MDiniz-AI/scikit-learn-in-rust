# Histogram boosting: which splits still need a search?

[Explore seven holdouts](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=scans#results)
· [Six rounds](histogram-scans.jsonl)
· [Eight-round recheck](histogram-scans-confirm.jsonl)
· [Resident models](histogram-scans-responses.jsonl)
· [Native trials](histogram-scans-pilots.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/648)

Bike, Housing and Bank trained faster than the previous Rust release
build in **18 of 18 pairs**. Rust overtook scikit-learn on Housing in
five of six rounds. Bank split 3–3. Scikit-learn still trained faster
on Bike in five rounds and on Fraud in all six.

The [previous study](histogram-training.md) identified five slow fits.
Across those five, the median within-round training time saving was
**30.7%** against previous Rust. Giving the two small controls equal
weight too brings the median down to **6.2%**. Both Rust builds returned
the same 157,730 predictions and probabilities for 76,876 queries.

## The seven fixed workloads

Each cost reads **previous Rust / new Rust / scikit-learn 1.10.0**.
Times are medians of six round medians. Response covers the entire
holdout. Peak RSS is the highest worker sample across rounds. Quality
shows **both Rust builds / scikit-learn**.

| Dataset · train / test | Metric | Quality | Fit ms | Response ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Breast Cancer · 455 / 114 | ROC AUC ↑ | 0.996362 / 0.996362 | 4.577 / 4.223 / 13.058 | 0.058 / 0.056 / 0.271 | 64.1 / 63.6 / 128.1 |
| Concrete · 824 / 206 | RMSE ↓ | 5.477883 / 5.477883 | 3.472 / 3.457 / 12.471 | 0.238 / 0.239 / 0.454 | 63.1 / 63.8 / 127.7 |
| Bike · 13,903 / 3,476 | MAE ↓ | 74.225283 / 74.225283 | 41.235 / 23.350 / 22.670 | 0.317 / 0.302 / 1.254 | 65.8 / 65.1 / 127.6 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56578.521862 / 56578.521866 | 53.450 / 37.954 / 45.260 | 0.894 / 0.917 / 4.456 | 67.9 / 69.6 / 130.6 |
| Bank · 36,168 / 9,043 | AP ↑ | 0.460730 / 0.460730 | 588.669 / 319.900 / 327.507 | 1.920 / 1.962 / 11.706 | 104.7 / 105.1 / 154.2 |
| Fraud · 227,845 / 56,962 | AP ↑ | 0.722263 / 0.722263 | 1,290.189 / 1,153.504 / 778.043 | 20.868 / 18.224 / 26.877 | 231.9 / 243.9 / 282.5 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | 0.928265 / 0.927594 | 3,038.251 / 2,915.622 / 2,102.314 | 5.227 / 6.251 / 17.365 | 158.2 / 158.7 / 212.8 |

AP is average precision. All three engines reproduced their own
[v5 outputs](benchatlas-v5/report.md). Equal scores can hide different
probabilities: the largest absolute difference between libraries was
0.01745 on Breast Cancer and 0.18942 on Human Activity Recognition (HAR).
The difference in Housing RMSE was under 0.000004.

### How often did the gains repeat?

For each round, the fit saving is `100 × (1 − new / previous)` in
percent. The table shows the median and range of those six savings.
Negative values mean more time. Win counts compare **fit / response /
peak RSS** in the same round. A tie earns no win.

| Dataset | Fit saved vs. previous Rust | Range | Wins vs. previous Rust | Wins vs. scikit-learn |
|---|---:|---:|---:|---:|
| Breast Cancer | 4.53% | −2.03 to 11.64 | 5 / 5 / 3 | 6 / 6 / 6 |
| Concrete | −2.94% | −11.38 to 9.52 | 2 / 2 / 1 | 6 / 6 / 6 |
| Bike | 45.02% | 37.17 to 53.40 | 6 / 4 / 1 | 1 / 6 / 6 |
| Housing | 30.73% | 17.37 to 36.96 | 6 / 3 / 3 | 5 / 6 / 6 |
| Bank | 43.22% | 35.57 to 49.55 | 6 / 3 / 4 | 3 / 6 / 6 |
| Fraud | 6.21% | −18.73 to 59.12 | 4 / 4 / 3 | 0 / 6 / 6 |
| HAR | −1.87% | −28.86 to 8.69 | 3 / 1 / 3 | 1 / 6 / 6 |
| All pairs | | | 32 / 22 / 18 | 22 / 42 / 42 |

On Bank, new Rust had a lower median fit time than scikit-learn but
lost by 1.06% at the median of the paired percentages. Pairing matters
when workers vary this much. On Fraud, previous Rust took 1.10–2.67 s
per fit and new Rust took 1.06–1.90 s. Its peak RSS rose by 12 MiB.
The data support a training improvement on three workloads. They give
little evidence for faster prediction or lower memory versus previous Rust.

### Did the short fits or the slower responses regress?

Concrete lost four fit pairs. HAR lost five response pairs. We repeated
both short controls, Fraud and HAR with the **same installed wheels**,
eight rounds and three calls per phase. This run also recorded process
CPU time around each elapsed interval. Each triple keeps the same order
as above. The last column compares the new Rust wheel with previous Rust.

| Dataset | Fit ms | Response ms | Peak RSS MiB | Wins · fit / response / RSS |
|---|---:|---:|---:|---:|
| Breast Cancer | 2.837 / 2.772 / 7.422 | 0.029 / 0.030 / 0.132 | 63.4 / 62.9 / 127.3 | 7 / 2 / 4 |
| Concrete | 2.617 / 2.527 / 9.542 | 0.140 / 0.134 / 0.289 | 63.2 / 63.4 / 128.1 | 5 / 4 / 4 |
| Fraud | 1,079.208 / 1,084.280 / 714.596 | 15.370 / 15.874 / 26.989 | 236.3 / 239.2 / 281.2 | 4 / 2 / 4 |
| HAR | 4,139.885 / 3,970.644 / 2,836.387 | 9.426 / 9.548 / 18.658 | 159.0 / 158.8 / 215.1 | 5 / 3 / 4 |

The short fits saved 3.46% and 2.04% within pairs. The 96 workers
completed 576 timed calls with no warnings. New Rust beat scikit-learn
in all 32 response and peak-memory pairs, but lost all 16 large fits.
On HAR the median paired saving against previous Rust was only 0.45%
in training CPU time. Response CPU time **rose 6.27%** and elapsed
time rose 4.89%. Fraud responses cost 4.68% more CPU time and 6.42%
more elapsed time. We keep this repeat separate from the primary run.

### What if the model is already fitted?

We fitted one model per engine in separate processes and alternated
full probability batches without intervening fits. Each of eight
rounds used the recheck's engine order, one warm-up per turn and nine
timed calls. All **432 calls** reproduced the frozen probability hashes.
The [runner](../../benchmarks/benchatlas_responses.py) also checked the
input bytes, installed code and class order. Checks and communication
between processes were outside the timed interval.

| Dataset | Elapsed ms | CPU ms | Paired saving vs. previous Rust · elapsed / CPU | Wins · elapsed / CPU |
|---|---:|---:|---:|---:|
| Fraud | 32.1771 / 31.1698 / 53.9180 | 26.9270 / 26.9550 / 41.9925 | −4.95% / −0.29% | 3 / 3 |
| HAR | 15.6951 / 13.6213 / 60.6894 | 12.9305 / 12.6565 / 53.3515 | 7.52% / 1.89% | 6 / 5 |

The HAR slowdown did not repeat with resident models. Fraud still lost
five elapsed pairs, but its median CPU difference fell below 0.3%.
Elapsed savings on Fraud ranged from −14.43% to 40.30%. The prediction
code is identical and the direction of the differences depends on the
run. We attribute a gain only to training. New Rust beat scikit-learn on
both clocks in all 16 resident-model pairs.

## What the tree grower skips

- Bank has 44 binary columns out of 50. For a block of two-bin columns
  without missing values, the [grower](../../src/ensemble/histogram/tree.rs)
  keeps the low and high gradients and curvatures in separate sums.
  It reads the derivatives once per block, including a final block of
  fewer than four columns.
- In a tree where every training row has curvature exactly one, the
  curvature sum already counts rows. This holds for ordinary squared
  error on Bike and Housing. A single non-unit value disables the shortcut.
  In particular, zero-weight rows still count toward the minimum leaf size.
  Both shortcuts start at 256 rows per node.
- When the right side plus **all** missing rows is too small for a leaf,
  moving the cut farther right can only remove rows. Search stops there.
  A node without missing rows needs only one direction. The algorithm
  computes suffixes independently to avoid subtracting two large, nearly
  equal sums. It retains the order of samples, feature draws and gain ties.

The [regression tests](../../tests/histogram_boosting.rs) exercise the
255/256-row boundary, tied indicators, partial blocks, missing values,
rare curvature and zero weights. A local comparison covered 288 fitted
states, 2,790 trees and 7,479,875 leaf assignments and raw stage values,
including 96 validation partitions and 80 early stops. Each candidate
matched the reference digest
`b1e6a236ff3a984c932c89d89dc22f9e8e2f0c878d2ddf86eb01556e3996fcd4`.

## What we dropped

An early build reused a Cargo artifact. We discarded its timings,
cleaned the affected packages and checked the manifest path, emitted
library and assembly before each comparison. The [14 native pilot
recordings](histogram-scans-pilots.jsonl) contain one JSON object per
experiment, with build hashes, input hashes, warm-ups and every timed fit.
These exploratory runs used 12–40 stages, four or six reversed-order
rounds and one to three calls. They guided implementation choices.
Only the installed-wheel runs above measure the Python API.

| Native pilot | Observation vs. reference |
|---|---|
| Shared column extent | All five bounds checks survived compilation. Median fit cost rose 2.23% on the five targets. |
| Unit curvature alone | Bike saved 6.92% and Housing 4.41%. Concrete cost 2.37% more. |
| Dominant-bin pruning with unit counts | Saved 5.25% across the five targets. Reusing scratch and excluding counts saved 1.81%. |
| Four-column byte tiles | Saved 2.12%, but Bike cost 11.09% more. Separate sums and counts cost 1.83% more at the median. |
| Deferred count checks | Saved 0.27%. Grouping tails with pruning saved 3.43%, with large timing swings. |
| Two-bin sums | Bike, Housing and Bank saved 42.59%, 35.46% and 20.80%. A shorter run cost 8.90% more on HAR. |
| Separate continuous dispatch | Fraud cost 7.19% more and HAR 12.34% more. |
| Aligned scratch and a non-inlined scan | Breast Cancer and Concrete cost 6.05% and 11.02% more. |
| Final cut rules and indicator sums | Saved 29.95% across the five targets at 24 stages, with positive medians on both small controls. |

## Reproduce

Use the [v5 build guide](benchatlas-v5/README.md#measure-the-wheels),
including checked-hash bytecode. Install release wheels at
[`815444ba`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/815444bacbdaf9d282e83e40ab8dbb047d1e9feb)
and [`76006a1e`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/76006a1e821107b76e7a3d774ff3f950074b9aae)
in `$OLD` and `$NEW`. The Python sources matched byte for byte. The only
library change was in `src/ensemble/histogram/tree.rs`. The recordings
identify the native binaries and the runner separately.

Apple M5 Pro, macOS 26.4.1, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1,
scikit-learn 1.10.0, rustc 1.100.1. Each worker had one requested
thread, 40 stages, 15 leaves at most, 64 bins, L2 penalty 1, seed 42
and no early stopping. Preprocessing used training rows only. Engine
order reverses every second round. The six-round study used 126 fresh
workers, 504 timed calls and no warnings.

Peak RSS includes the interpreter, data, model and temporary storage
during a warm-up per phase. Short peaks may escape sampling. Timings
include Python calls and input copies. They exclude startup, shared
preparation, output checks and metric computation. Each dataset has one
vote in the median across datasets. Rounds are repeated measurements.

Run the primary study with the
[runner at `76006a1e`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/76006a1e/benchmarks):

```sh
hist() {
  PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
    --models hist --tol 1e-4 --three-way --baseline "$OLD" --check-bytecode \
    --old-revision 815444bacbdaf9d282e83e40ab8dbb047d1e9feb \
    --new-revision 76006a1e821107b76e7a3d774ff3f950074b9aae \
    --verify-screen docs/research/benchatlas-v5/screen.jsonl "$@"
}
hist --datasets cancer concrete bike housing bank fraud har \
  --rounds 6 --repeats 2 --output target/scans.jsonl
```

Switch to the [CPU recorder at `eec6f8b8`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/eec6f8b87e7c5030e3f9c457bc1a65015bda85a0/benchmarks)
for the repeat, keeping the same `hist` shell function and installations:

```sh
hist --datasets cancer concrete fraud har \
  --rounds 8 --repeats 3 --output target/scans-confirm.jsonl
```

Use the [response runner at `038f2e82`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/038f2e82/benchmarks)
with the local recheck recording (the runner checks binary identities):

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas_responses.py \
  "$ATLAS" target/scans-confirm.jsonl --baseline "$OLD" --datasets fraud har \
  --repeats 9 --output target/scans-responses.jsonl
```

Use the v6 reporter at `eec6f8b8` or later to inspect the two fit
recordings offline with Python's standard library:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/histogram-scans.jsonl \
  --csv scans.csv > scans.md
python3 -S benchmarks/benchatlas_report.py docs/research/histogram-scans-confirm.jsonl \
  --csv scans-confirm.csv > scans-confirm.md
```

SHA-256 of the six-round recording:
`600bc519157dfe25cdf486938b12e6e2d863a48f3901451f199555188d5cd468`.
The recheck's SHA-256 is
`301bb2098062eeeeced3ee4717c5fcd6435f2b0c5103ff3a19e96a13405d19bb`.
The resident-model recording's SHA-256 is
`1320d1e2100b47ee9e9ecc06347a19d317d6f87ec8bb3da5b3d460d5a624afca`.
