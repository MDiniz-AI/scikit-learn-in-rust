# Can an hourly calendar improve Bike Sharing forecasts?

**Yes, on the supplied chronological holdout.** Compared with the dense
calendar on the same Rust wheel, the sparse hourly model with an integer
lookup reduced MAE by **31.7%**, fit **5.33×** faster, responded **5.20×**
faster and lowered peak worker RSS by **10.9 MiB**. This is a change
to the forecasting recipe. Each library can use the same features.

The [v2 calendar Ridge](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v2&case=bike-calendar#results)
learns a different hourly profile on working days and days off, but
the estimated year and season effects are the same at 3 a.m. and at
rush hour. [Issue #609](https://github.com/dmoliveira/scikit-learn-in-rust/issues/609)
asks whether varying those effects by hour helps on later dates.

## What the model can see

The [prepared UCI split](https://dmoliveira.github.io/bench-atlas/datasets/bike/)
provides 13,903 training hours followed by 3,476 holdout hours starting
at noon on 7 August 2012. The loader verifies the CSV and row ID hashes,
chronological order, disjoint IDs and the seven calendar fields. Fifteen
test rows match a training row after calendar projection. Repeated
calendar combinations are expected. Weather, casual and registered
rental counts, past demand and future labels are excluded.

All recipes use `Ridge(alpha=1)` with an unpenalized intercept. A slot
is the hour plus 24 on working days. Each encoder learns categories only
on the fitting prefix. An unknown level contributes no indicator.

1. **Calendar** reproduces the standardized dense one-hot features for
   season, year, month, slot, holiday and weekday. The runner checks
   the full encoded train/target/query hash against v2.
2. **Sparse** uses the same categories without standardization. This
   changes the effective penalty as well as the storage format.
3. **Hourly** keeps the shared slot, month, holiday and weekday. It
   replaces year and season with year × slot and season × slot, in CSR.
   A new interaction can still use the shared hourly profile.

## Training-only choice

Refit the encoder and model at each cutoff, predict the next 1,344
observations and minimize mean absolute error (MAE, rentals/hour).
All three validation blocks end within the supplied training split.
The runner records the winning recipe before evaluating the holdout.
The historical holdout results were already public; this is a follow-up
on the same dates, not an independent second test period.

| Training rows | Calendar | Sparse | Hourly |
|---|---:|---:|---:|
| 9,871 | 78.95 | 79.23 | **69.45** |
| 11,215 | 98.14 | 98.42 | **56.33** |
| 12,559 | 87.00 | 87.27 | **45.35** |
| Mean validation MAE ↓ | 88.03 | 88.31 | **57.04** |

The hourly model won every validation window. Refitting it on the full
training set reduced holdout MAE from **85.13 to 58.15** (31.7%). The
sparse additive control scored 85.37. The improvement comes from the
interactions, not just the change to sparse storage. The hourly matrix
has 357 columns instead of 75, but stores only six ones per training
row, 83,418 entries in total.

## Paired release wheels

The [raw recording](bike-calendar.jsonl) includes the training choice,
source, array and prediction hashes, errors against NumPy and
every timed call. Each of six rounds shuffles the nine engine/recipe
combinations or reverses the preceding order. Fresh workers receive the
same raw float64 calendar rows. **Fit includes feature construction,
encoder fitting, scaling where applicable and the Ridge fit. Response
includes transformation and prediction for all 3,476 rows.** These
times have a wider scope than the original estimator-only screen.

The runner requests one thread per engine and samples worker RSS during
separate warm-ups. Peak RSS includes imports, raw inputs, temporary
features and fitted state. Sampling can miss brief peaks. CSV loading,
model selection, reference solves and scoring are outside the worker.
Reported times are medians of six round medians, each from five calls.

Each triple is historical Rust `fdfa4413` / Rust `3f8f8ad2` /
scikit-learn 1.10.0, on an Apple M5 Pro. MAE agrees to six decimals
across all three engines.

| Recipe | MAE ↓ | Fit ms ↓ | Response ms ↓ | Peak MiB ↓ |
|---|---:|---:|---:|---:|
| Calendar | 85.129493 | 14.683 / 13.801 / 12.047 | 1.481 / 1.237 / 1.601 | 141.8 / 140.4 / 145.0 |
| Sparse | 85.374613 | 10.951 / 2.889 / 11.140 | 0.872 / 0.731 / 1.047 | 132.4 / 130.3 / 125.6 |
| Hourly | 58.152161 | 20.039 / 5.240 / 21.060 | 1.013 / 1.107 / 0.964 | 131.9 / 130.8 / 127.7 |

On `3f8f8ad2`, hourly fit was faster than calendar in 6/6 rounds
(1.59–3.72×) and used less memory in 6/6 (126.6–130.8 vs.
138.2–140.4 MiB). Response improved in only 4/6 (0.78–1.88×).
Historical Rust and scikit-learn needed more fit time in all six
rounds for the hourly recipe. The current [indicator solver](rossmann-ridge.md)
can work on counts of feature pairs instead of rescanning observations
on every solver iteration.

### Prediction checks

The first replay stopped on a difference beyond 1e-7 rentals/hour.
An independent NumPy solve on the centered, augmented system showed
that only historical Rust's sparse LSQR missed that bound. Its stopping
tolerance is relative to the linear system, not an absolute bound on
each prediction. The recording keeps a count and maximum for each arm.

| Recipe | Absolute error bounds · historical / current / scikit-learn | Historical rows above 1e-7 |
|---|---:|---:|
| Calendar | 1.18e-11 / 1.18e-11 / 1.27e-10 | 0 |
| Sparse | 3.33e-7 / 2.49e-11 / 7.41e-10 | 375 |
| Hourly | 6.67e-7 / 5.81e-11 / 4.88e-9 | 616 |

The historical sparse measurements are retained up to 1e-6 for
diagnosis. Every current Rust prediction must agree within 1e-8, and
every scikit-learn prediction within 1e-7. scikit-learn uses LSQR
with `tol=1e-12` on CSR. The reference runs outside the timed workers.

## Faster encoding of the selected model

After the mixed response result, we repeated the comparison with an
additional implementation of **the same hourly model**. The calendar
codes are bounded integers. A table maps each field and code to its
column, in the same order as `OneHotEncoder`. Only levels seen during
fit get a column. The encoder can emit CSR rows directly, skipping
new levels at prediction time. It uses the same Python/NumPy code for
all engines. The runner checks the complete packed input and every
prediction against the ordinary hourly encoder. All hashes matched.

The [confirmation](bike-calendar-lookup.jsonl) used eight rounds of
seven calls with twelve engine/encoder combinations per round. The
middle entry now uses `e7fcd04f`, the combined CSR and RidgeClassifier
release build. The first and last entries are still `fdfa4413` and
scikit-learn. Selection, the holdout and the three original recipes'
prediction hashes matched the six-round run.

| Recipe | MAE ↓ | Fit ms ↓ | Response ms ↓ | Peak MiB ↓ |
|---|---:|---:|---:|---:|
| Calendar | 85.129493 | 11.724 / 10.764 / 7.605 | 1.069 / 1.055 / 0.924 | 142.0 / 140.5 / 140.7 |
| Sparse | 85.374613 | 8.300 / 2.692 / 9.344 | 0.651 / 0.616 / 0.642 | 130.4 / 130.9 / 126.3 |
| Hourly | 58.152161 | 15.094 / 4.640 / 18.277 | 0.657 / 0.745 / 0.760 | 130.6 / 133.6 / 125.0 |
| Hourly with lookup | 58.152161 | 15.821 / **2.018** / 14.328 | 0.248 / **0.203** / 0.221 | 129.8 / 129.6 / **124.2** |

On the combined wheel, the lookup recipe beat the dense calendar for
fit (4.42–7.25×), response (3.81–6.19×) and peak memory in **8/8**
rounds. The measured RSS ranges were 138.4–140.5 vs. 126.5–129.6 MiB.
Against the *same* hourly model with `OneHotEncoder`, the lookup alone
improved median fit 2.30× and response 3.68×, each in 8/8 rounds.

With identical lookup inputs, current Rust fit faster than historical
Rust and scikit-learn in all eight rounds. Response beat scikit-learn
in only four rounds, and scikit-learn used less peak memory in every
round. The across-the-board improvement is relative to the previous
calendar recipe on the same Rust wheel.

## Replay

Use the [v2 environment](benchatlas-v2/README.md#rerun-from-source)
with the historical `fdfa4413` release wheel installed at `$OLD` and
`3f8f8ad2` in the active environment for the [first run](https://github.com/dmoliveira/scikit-learn-in-rust/blob/3f7900ce/benchmarks/benchatlas_bike.py).
For the second command install the release wheel built at `e7fcd04f`
and use the [runner with lookup](../../benchmarks/benchatlas_bike.py).
The runner verifies the split against the checked-in v2 recording.
Keep the dataset outside the repo.

```sh
python benchmarks/benchatlas_bike.py "$ATLAS" --baseline "$OLD" \
  --old-revision fdfa4413 --new-revision 3f8f8ad2 --rounds 6 --repeats 5 \
  --output target/bike-calendar.jsonl

python benchmarks/benchatlas_bike.py "$ATLAS" --baseline "$OLD" \
  --old-revision fdfa4413 --new-revision e7fcd04f --lookup --rounds 8 --repeats 7 \
  --output target/bike-calendar-lookup.jsonl
```
