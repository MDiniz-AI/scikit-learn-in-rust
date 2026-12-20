# Extra Trees: the same votes on nine holdouts

[Interactive comparison](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=forest#results)
· [Raw trials](extra-trees.jsonl)
· [Response issue](https://github.com/dmoliveira/scikit-learn-in-rust/issues/613)
· [Training issue](https://github.com/dmoliveira/scikit-learn-in-rust/issues/614)

Across the nine frozen cases, median fit was **1.88× faster** and median
full response **2.45× faster** than the previous Rust build, taking the
median of the nine per-case speedups. Both timings improved on all nine
cases and in 52 of 54 paired rounds each. All **188,456 probabilities
and regression predictions** for 85,489 queries matched byte for byte.
Each library also reproduced its own original and v2 output hashes.

Compared with scikit-learn, new Rust had the lower median fit time in
**5/9** cases, lower median response time in **7/9**, lower sampled peak
RSS in **9/9** and the better primary score in **4/9**. On Fraud, Rust
trained 2.54× faster than scikit-learn and won all six fit comparisons,
but scikit-learn ranked fraud better. Its median response was also
4.5 ms faster; response wins split three apiece.

## Results

Triples are **previous Rust / new Rust / scikit-learn**. The Rust score
applies to both builds. AP means average precision. Times in ms are
medians of six round medians. Peak MiB is the highest worker sample.

| Dataset · train / test | Metric | Rust / scikit-learn | Fit ms | Response ms | Peak MiB |
|---|---|---:|---:|---:|---:|
| Fraud · 227,845 / 56,962 | AP ↑ | .785131 / .795105 | 7,589.371 / 2,135.875 / 5,427.494 | 290.359 / 126.604 / 122.104 | 227.1 / 221.3 / 279.9 |
| OGBG-MolHIV · 32,901 / 4,113 | ROC AUC ↑ | .764042 / .757127 | 4,447.951 / 907.639 / 874.391 | 19.319 / 8.876 / 8.994 | 139.7 / 136.2 / 186.7 |
| Bank · 36,168 / 9,043 | AP ↑ | .428640 / .429022 | 2,647.027 / 930.877 / 906.277 | 69.354 / 22.071 / 37.931 | 114.7 / 114.0 / 180.5 |
| HAR · 7,352 / 2,947 | Macro F1 ↑ | .926774 / .929380 | 653.983 / 347.384 / 371.922 | 15.982 / 10.426 / 8.562 | 156.9 / 154.8 / 202.9 |
| Bike · 13,903 / 3,476 | MAE ↓ | 71.515774 / 71.675632 | 278.094 / 248.682 / 226.970 | 19.309 / 5.036 / 5.838 | 96.0 / 95.6 / 172.2 |
| Housing · 16,512 / 4,128 | RMSE ↓ | 56,490.40 / 55,111.23 | 1,079.233 / 791.425 / 733.369 | 41.402 / 16.290 / 27.415 | 108.5 / 103.3 / 196.8 |
| ECG5000 · 500 / 4,500 | Macro F1 ↑ | .541781 / .558710 | 10.809 / 7.245 / 27.531 | 10.217 / 7.089 / 7.237 | 73.5 / 73.1 / 135.5 |
| Breast Cancer · 455 / 114 | ROC AUC ↑ | .998512 / .997024 | 7.053 / 3.271 / 25.912 | .437 / .178 / 1.524 | 62.9 / 62.7 / 128.1 |
| Concrete · 824 / 206 | RMSE ↓ | 5.234042 / 5.424042 | 33.307 / 28.931 / 41.942 | 1.383 / .358 / 2.466 | 66.0 / 65.7 / 134.5 |

### How often did the difference repeat?

Speedups divide the previous Rust median by the new Rust median. Ranges
show the smallest and largest within-round ratios. Each win count is
out of six; the last two columns give the fit / response counts.

| Case | Fit speedup (range) | Response speedup (range) | Wins vs previous Rust | Wins vs scikit-learn |
|---|---:|---:|---:|---:|
| Fraud | 3.55× (1.01–4.54) | 2.29× (0.96–3.23) | 6 / 5 | 6 / 3 |
| OGBG-MolHIV | 4.90× (2.86–7.51) | 2.18× (0.66–6.14) | 6 / 5 | 2 / 3 |
| Bank | 2.84× (2.39–4.51) | 3.14× (1.05–8.49) | 6 / 6 | 2 / 5 |
| HAR | 1.88× (1.63–2.22) | 1.53× (1.13–1.95) | 6 / 6 | 3 / 2 |
| Bike | 1.12× (1.02–1.24) | 3.83× (2.97–5.36) | 6 / 6 | 1 / 5 |
| Housing | 1.36× (1.04–2.02) | 2.54× (1.42–5.08) | 6 / 6 | 1 / 6 |
| ECG5000 | 1.49× (1.20–1.77) | 1.44× (1.33–1.76) | 6 / 6 | 6 / 5 |
| Breast Cancer | 2.16× (1.98–2.30) | 2.45× (1.80–4.89) | 6 / 6 | 6 / 6 |
| Concrete | 1.15× (0.65–1.37) | 3.86× (3.26–4.96) | 4 / 6 | 5 / 6 |

The largest Rust fit gain was on the molecular count table. It still
took 33 ms longer than scikit-learn at the median. Bank, Bike and
Housing also had slower median fits. HAR and Fraud were the two
remaining response losses. Close rankings varied across rounds.

New Rust used less sampled peak memory than scikit-learn in all 54
paired comparisons. Against previous Rust, all nine maxima were lower
but only 41 of 54 individual rounds were lower. On Bike, for example,
the 0.4 MiB difference in maxima went with just two lower rounds.

## What changed

**Training.** Extra Trees draws one random threshold for each candidate
feature. Sorting is unnecessary. The previous implementation still
copied each feature's values and row IDs into a sorting buffer. The new
one scans the column directly and remembers which columns are constant
in the current subtree. The Python binding makes its owned training copy
column-major. The native API still accepts either layout.

A known constant still participates in the seeded feature shuffle. As
before, it consumes neither a threshold draw nor a place in the budget
of nonconstant features. A column constant in the left subtree can vary
in the right one, so each pending node restores its own inherited set.
All-missing columns are constant; a single observed value alongside
missing rows can still split.

For unit weights, Gini impurity needs only class counts. We count the
left side and get the right by subtraction. With at most 2²⁶ rows the
sum of squared counts cannot exceed 2⁵², so the integer tallies give
the same floating-point losses, even for tied candidates. The shortcut
covers two to 32 classes. Other criteria, weights, larger histograms
and regression keep the general statistics. Ordinary CART still sorts.

**Response.** Random Forest and Extra Trees process up to 512 rows at
a time. For each tree, four row-major queries advance together until
one reaches a leaf. The other queries finish from their current nodes.
Short tails and strided inputs use scalar walks. Every row adds leaf
values in estimator order, using the same float32 feature comparison
and missing-value direction. There is no additional copy of the forest.

The [original prototype](https://github.com/dmoliveira/scikit-learn-in-rust/commit/5f0156b3)
tested binary counting and interleaved queries. These measurements
compare the production wheel with the extended implementation, rather
than comparing timings collected on different days.

## Protocol

All nine Extra Trees cases in [version 2](benchatlas-v2/README.md) use
32 trees, depth limit 16, no bootstrap and seed 42. These parameters
are the same in both libraries. Equal seeds do not produce identical
trees across libraries. The runner verifies the supplied split, input
buffers, holdout labels and provenance against the frozen v2 recording.
It checks probability columns, normalization and complete Rust output
hashes every round.

The Fraud and Bike splits are chronological. HAR separates participants.
OGBG-MolHIV uses the official scaffold split and 120 atom-count features
without bonds. ECG5000 uses the supplied beat split, which is not
patient-disjoint. The other splits are random or stratified as recorded
in the source metadata. The prepared data report six test rows matching
training in Concrete, 15 in Bike and five in Bank. We retain those rows
to reproduce the original evaluation.

Release Python wheels: `e7fcd04f` (package sources identical to `main`
at `272fccec`) and `5af0bd02`. Apple M5 Pro, macOS 26.4.1, rustc
1.100.1, CPython 3.12.16 and scikit-learn 1.10.0. One thread requested
per engine. Six rounds per case, reversing engine order in consecutive
pairs. Each of 162 fresh workers warms up each phase and then times three
calls. Response means `predict_proba` on the full classification holdout
or `predict` on the full regression holdout. Times include binding copies.
Shared data preparation and scoring are outside the clocks.

Peak RSS is the largest sample from the fit or response warm-ups,
including the worker runtime, inputs, temporaries and model. Sampling
can miss brief peaks. Rounds repeat timings on the same machine, rows
and trees. They provide no additional samples for measuring accuracy.

## Replay

Use the [v2 setup](benchatlas-v2/README.md#rerun-from-source). Install
the previous release wheel at `$OLD` and the candidate in the active
environment. The data and fitted models stay local.

```sh
python benchmarks/benchatlas.py "$ATLAS" \
  --datasets fraud mol bank har bike housing ecg cancer concrete --models extra \
  --three-way --baseline "$OLD" --old-revision e7fcd04f --new-revision 5af0bd02 \
  --rounds 6 --repeats 3 --verify-screen docs/research/benchatlas-v2/screen.jsonl \
  --output target/extra-trees.jsonl
python3 benchmarks/benchatlas_report.py docs/research/extra-trees.jsonl \
  --csv target/extra-trees.csv
```

The second command only needs the recording and Python's standard
library. It also prints every engine's minimum and maximum timed calls.
For the weighted reference trees, sibling constants, scalar votes and
serialized state checks:

```sh
cargo test --locked --features serde --test forest --test tree --test tree_state
```
