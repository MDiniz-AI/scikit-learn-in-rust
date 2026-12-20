# Binary logistic regression: four rows at a time

[Interactive results](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=binary&case=santander-linear#results)
· [Raw trials](binary-logistic.jsonl)
· [Question and case list](https://github.com/dmoliveira/scikit-learn-in-rust/issues/618)

On Santander, training fell from **442 to 185 ms** and returning both
probability columns for 40,000 transactions took **6.30 instead of
10.24 ms**. Santander and Adult were faster on both phases in all
six rounds. Scikit-learn was still faster on both phases in every
round for four of the five datasets. The exception was Breast Cancer,
the smallest training set and query batch.

The two Rust wheels took the same number of steps and returned the
same **464,800 probability values** across 232,400 queries. Each
engine reproduced its own output hashes from both previous screens.
The change improved speed, with no consistent effect on peak memory.

## Five holdouts

Scores and step counts are **Rust / scikit-learn**. Both Rust builds
share one column. AP means average precision. Porto uses normalized
Gini with ties resolved in the original test order. Small score
differences on a single split do not establish a quality ranking.

| Case | Train / test / features | Metric | Score | L-BFGS steps |
|---|---:|---|---:|---:|
| Santander | 160,000 / 40,000 / 200 | ROC AUC ↑ | 0.859873 / 0.859862 | 8 / 8 |
| Porto Seguro | 476,169 / 119,043 / 57 | GINI ↑ | 0.251322 / 0.251319 | 14 / 14 |
| Adult | 32,561 / 16,281 / 108 | ROC AUC ↑ | 0.904374 / 0.904367 | 30 / 33 |
| Fraud | 227,845 / 56,962 / 30 | AP ↑ | 0.737544 / 0.740412 | 18 / 22 |
| Breast Cancer | 455 / 114 / 30 | ROC AUC ↑ | 0.996032 / 0.996032 | 20 / 20 |

Triples are **previous Rust / new Rust / scikit-learn**. Times are
medians of six round medians. Memory is the highest sampled worker RSS.

| Case | Fit ms | Full response ms | Peak MiB |
|---|---:|---:|---:|
| Santander | 441.538 / 184.647 / 100.926 | 10.240 / 6.298 / 3.196 | 689.7 / 689.6 / 439.1 |
| Porto Seguro | 377.893 / 291.245 / 133.445 | 5.598 / 5.305 / 2.168 | 604.4 / 604.3 / 401.0 |
| Adult | 135.467 / 66.826 / 44.601 | 1.795 / 1.020 / 0.696 | 144.9 / 144.7 / 160.8 |
| Fraud | 184.345 / 148.530 / 120.034 | 2.100 / 1.578 / 1.337 | 216.0 / 214.0 / 207.9 |
| Breast Cancer | 0.552 / 0.441 / 2.781 | 0.009 / 0.008 / 0.164 | 62.0 / 62.4 / 119.4 |

### Did the gains repeat?

Speedups divide the previous Rust median by the new Rust median.
Parentheses show the smallest and largest within-round ratios.
Win counts give faster **fits / responses**, each out of six.

| Case | Fit speedup (range) | Response speedup (range) | Wins vs previous Rust | Wins vs scikit-learn |
|---|---:|---:|---:|---:|
| Santander | 2.39× (1.68–5.06) | 1.63× (1.48–1.69) | 6 / 6 | 0 / 0 |
| Porto Seguro | 1.30× (0.80–6.18) | 1.06× (0.60–5.69) | 3 / 4 | 0 / 0 |
| Adult | 2.03× (1.47–4.25) | 1.76× (1.32–4.11) | 6 / 6 | 0 / 0 |
| Fraud | 1.24× (0.84–1.77) | 1.33× (0.80–3.32) | 5 / 5 | 0 / 0 |
| Breast Cancer | 1.25× (0.85–1.50) | 1.13× (0.68–2.47) | 4 / 3 | 6 / 6 |

The median of the five speedups was **1.30× for fit and 1.33× for
response**. Each phase was faster in 24 of 30 paired rounds. Peak
RSS was lower in just 14 of 30. The largest memory gaps relative to
scikit-learn were on Santander (+250.5 MiB) and Porto (+203.3 MiB).
The Python binding copies dense inputs before releasing the GIL. A
single float64 training matrix occupies 244.1 and 207.1 MiB respectively.
The median increase over each worker's pre-fit RSS was 253.2 and
224.1 MiB in new Rust, compared with 7.2 and 12.2 MiB in scikit-learn.
These increases include the model and solver workspace too.

### Eight-round repeat

Porto fits and Breast Cancer responses split the initial six rounds
evenly. We [specified a repeat](https://github.com/dmoliveira/scikit-learn-in-rust/issues/618#issuecomment-7885043435)
on both cases with five calls per phase. The [48 fresh workers](binary-logistic-confirm.jsonl)
reproduced all six output hashes and step counts. These timings are
separate from the initial five-case comparison.

| Case | Fit ms | Full response ms | Peak MiB |
|---|---:|---:|---:|
| Porto Seguro | 527.871 / 319.363 / 209.552 | 6.396 / 5.091 / 4.097 | 605.0 / 604.5 / 400.9 |
| Breast Cancer | 0.457 / 0.346 / 2.411 | 0.005 / 0.004 / 0.083 | 61.9 / 62.2 / 119.5 |

New Rust trained faster in **7/8 pairs** and responded faster in
**7/8 pairs** on each case. On Porto, fit improved 1.65× (within-round
range 0.82–2.25) and response 1.26× (0.52–1.84). Scikit-learn still
won seven fits and five responses. Breast Cancer fit improved 1.32×
and response 1.23×. For those 114 queries, the absolute difference
was about one microsecond (5.417 → 4.417 µs).

## What changed

A binary classifier computes one logit per sample. Adding the products
for a long row in a different order can change its last bits. In a fit,
that can change later L-BFGS steps. Instead, the new loop starts four
logits at their intercept, reads one coefficient and updates all four
rows before moving to the next feature. Each row still adds exactly the
same products in the same order.

Training uses the four scores in sample order to accumulate the loss,
intercept and coefficient gradients. Zero-weight samples contribute
nothing. The boundaries and reduction order of parallel shards stay
fixed. Prediction converts the four logits directly into the requested
outputs without allocating a second matrix. This path applies to
row-major dense inputs with at least 24 features. Short tails, narrower
inputs, strided matrices and CSR have scalar score paths. Multiclass
prediction shares the ordered dot-product routine and retains its
eight-row groups.

## Protocol

The [v2 screen](benchatlas-v2/README.md) identified a response gap on
Santander (200 features) and Porto Seguro (57). We added Adult (108),
chronological Credit Card Fraud (30) and Breast Cancer Wisconsin (30)
to compare batch sizes from 114 to 119,043 queries. These are the
[five prespecified cases](https://github.com/dmoliveira/scikit-learn-in-rust/issues/618),
not a rerun of all 71.

Santander and Porto use the stratified 80/20 split of the labeled
competition data, with seed 42. Porto treats −1 as missing and replaces
nominal codes with their training frequencies. Adult uses the official
split with training-only category levels. Fraud uses earlier transactions
for training, keeping boundary ties in the holdout. Breast Cancer uses
the supplied stratified split. Imputation and standardization use
training statistics only. The runner verifies provenance, both feature
buffers, labels and held-out truth against the v2 hashes.

All engines fit L2 logistic regression with an intercept, unit penalty,
`tol=1e-4` and `max_iter=500`. The release builds were `5af0bd02` (same
package sources as `main` at `9faf8f0f`) and `57392bcf`, compared with
scikit-learn 1.10.0. Apple M5 Pro, macOS 26.4.1, rustc 1.100.1, Python
3.12.16, NumPy 2.3.5, SciPy 1.18.1. One thread requested per engine.

Each case has six rounds. The runner shuffles engine order, then
reverses it in the next round. Each fresh worker warms up each phase
once, then times three calls. Fit and full-batch `predict_proba` include
the Python bindings and input copies. They exclude shared preprocessing,
scoring and worker start-up. Peak RSS is the largest worker sample
during either warm-up, including the runtime, inputs and model. Sampling
can miss short-lived allocations. Repetitions measure timing variation,
not additional evidence about prediction quality.

## Correctness checks

The worker checks class order, matrix shape, finite values, probability
bounds and row sums. The runner compares the complete float64 probability
matrices by SHA-256. The offline reporter also checks the two Rust builds
took the same number of optimization steps and each engine repeated its
step count across rounds.

The [native controls](../../tests/classify.rs) compare weighted fits with
strided training and check margins against a scalar sum. They cover short
tails, overflow, both intercept settings and an extreme zero-weight row.
An installed-wheel comparison also checked 60 models with one and four
candidate threads, including cross-validation paths, reversed fold
indices, fitted-state round trips, CSR, Fortran order and three-class
controls. A separate scalar NumPy calculation reproduced the binary
margins and SciPy `expit` agreed with the positive probabilities.

## Response costs

The [phase probe](../../benchmarks/benchatlas_logistic_response.py)
times three operations independently: checking and copying the Python
input, computing probabilities on an already owned input, and calling
`predict_proba` on the public estimator. Before timing, it verifies the
input and full prediction hashes against v2, all margins against an
ordered NumPy sum, and positive probabilities against SciPy `expit`.

The [previous wheel](binary-logistic-before.jsonl) and
[new wheel](binary-logistic-after.jsonl) ran separately. Within each
run the three calls alternate between forward and reverse order for
12 repetitions after warm-up.
The samples below are medians in milliseconds for previous → new Rust.
Separate allocations and cache conditions mean these columns do not
add up. The six paired rounds above are the comparison of public calls.

| Dataset · queries | Input ms | Prepacked probabilities ms | Public response ms |
|---|---:|---:|---:|
| Santander · 1 | 0.00092 → 0.00077 | 0.00046 → 0.00038 | 0.00142 → 0.00117 |
| Santander · 32 | 0.00237 → 0.00192 | 0.00460 → 0.00225 | 0.00704 → 0.00425 |
| Santander · 40,000 | 1.328 → 1.232 | 5.370 → 2.785 | 6.723 → 3.968 |
| Porto · 1 | 0.00079 → 0.00063 | 0.00031 → 0.00025 | 0.00108 → 0.00088 |
| Porto · 32 | 0.00106 → 0.00075 | 0.00117 → 0.00073 | 0.00221 → 0.00146 |
| Porto · 119,043 | 1.038 → 0.869 | 3.414 → 2.046 | 4.538 → 2.920 |
| Fraud · 1 | 0.00071 → 0.00058 | 0.00029 → 0.00021 | 0.00102 → 0.00079 |
| Fraud · 32 | 0.00079 → 0.00067 | 0.00071 → 0.00046 | 0.00150 → 0.00112 |
| Fraud · 56,962 | 0.263 → 0.210 | 0.847 → 0.541 | 1.129 → 0.739 |

The two wheels reproduced every fitted coefficient and intercept hash
on these three splits. Prepacked scoring still took longer than input
conversion on all three full batches. Conversion itself and the
single-row control also measured faster in the second process, despite
neither using the new scoring loop. These are diagnostics, not isolated
estimates of the speedup from the new code.

## Replay

Follow the [v2 setup](benchatlas-v2/README.md#rerun-from-source). Use the
previous wheel at `$OLD`, with the candidate installed in the active
environment. To reproduce the repeat, change the dataset list to
`--datasets porto cancer`, use `--rounds 8 --repeats 5` and choose a
fresh output path. The report command works offline with the standard
library and either checked-in recording.

```sh
cargo test --locked --release --features serde --test classify \
  --test logistic_cv --test sample_weight_edges --test solver_stress
python benchmarks/benchatlas.py "$ATLAS" \
  --datasets santander porto adult fraud cancer --models linear --tol 1e-4 \
  --three-way --baseline "$OLD" --old-revision 5af0bd02 --new-revision 57392bcf \
  --rounds 6 --repeats 3 --verify-screen docs/research/benchatlas-v2/screen.jsonl \
  --output target/binary-logistic.jsonl
python3 benchmarks/benchatlas_report.py docs/research/binary-logistic.jsonl \
  --csv target/binary-logistic.csv
```

For the phase probe, run the following once per wheel in its own
environment, using a fresh output path for each.

```sh
python benchmarks/benchatlas_logistic_response.py "$ATLAS" \
  --repeats 12 --output target/logistic-phases.jsonl
```
