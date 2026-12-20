# Do median trees improve the Bike Sharing forecast?

**No.** With the same 40 trees and calendar inputs, switching from
squared error to absolute error raised mean absolute error (MAE) from
**74.23 to 79.51 rentals per hour** (+7.1%). Rust and scikit-learn
agreed on every median, 10th percentile and 90th percentile prediction.
The benefit here is the ability to ask for different percentiles.

We [fixed the protocol before the first run](https://github.com/dmoliveira/scikit-learn-in-rust/issues/629#issuecomment-7887998523).
The [v3 case](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v3&case=bike-hist#results)
still uses squared error. The [calendar Ridge experiment](bike-calendar.md)
uses different features.

## How often did the interval cover demand?

The two independent tail models bracketed **2,648 of 3,476 hours**
(76.18%) in both libraries. A central 80% interval thus fell short by
3.82 percentage points. The average width was 256.56 rentals. No lower
bound exceeded its upper bound. We counted endpoints as covered, left
predictions unclipped and used no calibration or test-set selection.
These are hourly observations in one chronological holdout.

| Objective | Metric ↓ | Rust | scikit-learn | Largest prediction gap |
|---|---|---:|---:|---:|
| Squared error | MAE | 74.225283 | 74.225283 | 0.000001384 |
| Absolute error | MAE | 79.513330 | 79.513330 | 0 |
| 10th percentile | Mean pinball loss at 0.1 | 18.455829 | 18.455829 | 0 |
| 90th percentile | Mean pinball loss at 0.9 | 15.264862 | 15.264862 | 0 |

For residual `r = observed − prediction`, pinball loss is the larger
of `q × r` and `(q − 1) × r`. At the 90th percentile an underestimate
costs nine times as much as an equal overestimate. Each row uses its
own objective; compare the engines within that row.

## What did each fit cost?

[Six rounds](bike-losses.jsonl), one thread. Times are medians of
within-round medians in milliseconds. Response covers all 3,476 hours.
RSS is the largest sampled worker peak across both phases and all
rounds. The final column counts rounds with the faster Rust fit.

| Objective | Fit · Rust / sklearn | Response · Rust / sklearn | Peak MiB · Rust / sklearn | Fit wins |
|---|---:|---:|---:|---:|
| Squared error | 43.029 / 22.840 | 0.335 / 1.442 | 64.6 / 127.8 | 0/6 |
| Absolute error | 43.372 / 33.654 | 0.293 / 1.188 | 65.1 / 129.9 | 0/6 |
| 10th percentile | 38.146 / 44.938 | 0.295 / 0.961 | 65.1 / 130.8 | 5/6 |
| 90th percentile | 40.885 / 49.329 | 0.286 / 1.503 | 64.4 / 128.8 | 3/6 |

Rust responded faster and used less peak memory in all 24 pairs.
Scikit-learn trained faster in all mean and median pairs. The 90th
percentile fit ranged from 35.64 to 60.66 ms in Rust and 34.24 to
59.84 ms in scikit-learn. Its median difference did not translate to
a consistent win. An interval needs **both** tail fits and responses.

Previous Rust only supported the mean: 37.676 ms fit, 0.270 ms response,
65.7 MiB and the same MAE. New Rust was slower in four of six pairs
on each timing. In the [preceding run](bike-losses-slopes.jsonl) the
median fit went the other way (51.338 → 49.377 ms). The three mean
controls reproduced their respective v3 output hashes in every run.

## Why keep the first, apparently better, 90th percentile?

The [initial run](bike-losses-initial.jsonl) at `750c3cfa` gave Rust a
lower pinball loss (15.112787) but a maximum prediction gap of **34.15**
and coverage of 2,638 hours. In tree two, inside a node with 6,179
training rows, `season ≤ 1.5` and `month ≤ 3.5` each sent 1,510
overpredictions left. Regrouping floating-point gradients into different
bins broke a mathematical tie.

Matching scikit-learn's float32 split gradients while keeping f64 sums,
losses and [residual percentiles](../sample-weights.md#which-percentile-does-a-leaf-predict)
made all 40 trees agree at `b8b1850e`. We retained the correction even
though its test loss was higher.

A separate synthetic check then exposed a missing-value tie on just
[six rows](../../tests/test_histogram.py). For the new objectives, tied
cuts on the same feature prefer missing-right, and the fallback checks
for NaNs in the whole training column. Bike has no missing values and
its outputs stayed identical. The final release wheel matched all
698,142 staged predictions on 144 synthetic fits, with 72 validation
splits and 16 early stops. A separate replay of the existing losses
matched previous Rust on 144 fits and 1,842 trees.

## Reproduce

Use [v3's environment and prepared inputs](benchatlas-v3/README.md).
The runner checks the input and target hashes, split, options and
three mean controls. The 13,903 training hours precede all 3,476 test
hours. Row IDs are disjoint; the source profile reports 15 matching
rows. Inputs are season, year, month, hour, holiday, weekday and
working-day flag. We used 40 stages, at most 15 leaves, 64 bins, L2
penalty 1, seed 42 and no early stopping across all four recipes.

Install the default-feature release wheel at `8b5621ee` in `$OLD` and
`a5d4ac96` in the active environment. Use the [runner](../../benchmarks/benchatlas_bike_losses.py)
at `a5d4ac96` for all three recordings, changing the candidate wheel,
revision and output path together. Apple M5 Pro, macOS 26.4.1,
rustc 1.100.1, Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1 and
scikit-learn 1.10.0.

```sh
python benchmarks/benchatlas_bike_losses.py "$ATLAS" --baseline "$OLD" \
  --old-revision 8b5621eecae17539fa041abc44edc6f186c07a5a \
  --new-revision a5d4ac9697c02607ce4c516ce938202254c53b90 \
  --rounds 6 --repeats 3 --output bike-losses.jsonl
```

Each recording used 54 fresh workers and 324 timed calls with no
warnings. The order reversed within each pair of rounds. Each phase
had one warm-up followed by three timed calls including Python input
copies. Startup, shared preparation and scoring were outside the timer.
RSS samples during warm-up include runtime, inputs and fitted model;
sampling can miss brief peaks.
