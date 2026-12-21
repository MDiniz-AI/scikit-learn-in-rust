# Two scores per review: sparse MultinomialNB

[Explore IMDb and News](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=terms#results)
· [All timed calls](binary-counts.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/696)
· [20-class scoring](sparse-multinomial.md)
· [CSR input costs](csr-input-buffers.md)

**Keep the two local sums.** Predicting probabilities for 25,000 IMDb
reviews took **6.83 ms**, down from 16.62 ms in the previous Rust wheel.
Scikit-learn took 13.39 ms. The new wheel finished sooner and used less
CPU in all six rounds against each reference. Scikit-learn still trained
faster in four rounds and used less peak memory in all six.

The earlier [class layout](sparse-multinomial.md) put all the weights
for each word next to one another. When there are two classes, we can
load both weights together and keep two running scores until the end of
the document. We start with the priors, visit the terms in their original
order and use the same log normalization. Skipping stored zeros matters:
a word can have log probability −∞ when smoothing is off.

## Two fixed text splits

Triples read **previous Rust / new Rust / scikit-learn 1.10.0**. Times
are medians of six round medians, in ms. Response is one `predict_proba`
on the entire test set. Peak RSS is the largest warm-up sample across
both phases and all rounds, in MiB. Scores and log losses agree at the
precision shown.

| Dataset · train / test | Primary score ↑ | Log loss ↓ | Fit | Response | Peak RSS |
|---|---:|---:|---:|---:|---:|
| IMDb · 25,000 / 25,000 | Accuracy 0.818960 | 0.421364 | 6.785 / 6.543 / 5.809 | 16.623 / 6.825 / 13.388 | 197.6 / 197.3 / 193.9 |
| 20 Newsgroups · 11,314 / 7,532 | Macro F1 0.671604 | 1.134386 | 4.800 / 4.600 / 8.360 | 5.611 / 5.223 / 4.774 | 119.2 / 118.5 / 158.4 |

| Dataset | Fit CPU | Response CPU | Added fit RSS | Added response RSS |
|---|---:|---:|---:|---:|
| IMDb | 6.647 / 6.369 / 5.767 | 16.549 / 6.772 / 13.347 | 55.00 / 55.02 / 3.12 | 0.30 / 0.22 / 0.48 |
| 20 Newsgroups | 4.815 / 4.617 / 8.355 | 5.614 / 5.238 / 4.770 | 31.45 / 31.45 / 27.90 | 6.02 / 5.92 / 3.03 |

Both Rust wheels returned identical hashes covering **200,640
probabilities**: two per review and 20 per newsgroup post. The largest
absolute differences from scikit-learn were `6.32e-14` and `3.34e-13`
respectively. Every worker checked class order, shape, finite values,
bounds and row sums. All three engines reproduced their v6 results.

IMDb uses the official labelled split, excluding the unlabelled pool.
News uses the official date split with headers, footers and quotes
removed. The source profiles flag 123 and 206 test rows respectively
matching training data. We kept the supplied splits for comparability.
All engines received identical CSR matrices from a shared training-only
TF-IDF fit (`min_df=2`, `max_features=50000`, `sublinear_tf=True`).
Both models use `alpha=0.1`.

## How often did the result repeat?

Each cell shows median percentage saved in the six pairs, range and
number of wins. We compute `100 × (1 − new / reference)` within
each round, then take the median. Negative values mean a higher cost.
The paired percentage can differ from the ratio of the two medians.

| Dataset · reference | Fit elapsed | Fit CPU | Response elapsed | Response CPU | Peak RSS |
|---|---:|---:|---:|---:|---:|
| IMDb · previous Rust | 2.08% (−20.73 to 24.84) · 4/6 | 1.45% (−14.21 to 21.85) · 4/6 | 55.56% (52.63 to 63.54) · 6/6 | 55.39% (52.60 to 63.54) · 6/6 | −0.01% (−1.36 to 1.58) · 3/6 |
| IMDb · scikit-learn | −6.28% (−43.64 to 14.04) · 2/6 | −7.71% (−36.69 to 10.57) · 2/6 | 43.26% (40.56 to 55.05) · 6/6 | 43.35% (39.37 to 54.79) · 6/6 | −2.67% (−4.33 to −0.22) · 0/6 |
| News · previous Rust | 5.19% (−3.66 to 12.31) · 5/6 | 5.16% (−3.66 to 11.85) · 5/6 | 8.48% (−32.65 to 10.17) · 5/6 | 8.40% (−30.12 to 10.03) · 5/6 | 0.11% (−0.04 to 0.59) · 4/6 |
| News · scikit-learn | 46.68% (40.42 to 51.10) · 6/6 | 46.57% (40.26 to 50.89) · 6/6 | −9.19% (−45.95 to 19.90) · 1/6 | −9.63% (−43.87 to 18.17) · 1/6 | 25.18% (25.15 to 25.28) · 6/6 |

The 20-class control uses the general loop. It lost one response round
to previous Rust by 30% on CPU, and five of six to scikit-learn. It
does not establish a general speedup. The training code did not change.
There is no consistent memory saving against previous Rust.

## What did it cost to copy the sparse inputs?

Public calls above include conversion to owned Rust buffers. After
these calls we separately timed conversion of the same inputs. Each
pair below reads **previous / new Rust**. The timings are independent;
subtracting them from the end-to-end calls would not isolate the scorer.

| Dataset · train / test entries | Train elapsed ms | Train CPU ms | Query elapsed ms | Query CPU ms |
|---|---:|---:|---:|---:|
| IMDb · 3,415,810 / 3,320,908 | 3.502 / 3.153 | 3.468 / 3.123 | 3.162 / 3.071 | 3.162 / 3.046 |
| News · 1,041,419 / 650,992 | 1.030 / 0.983 | 1.025 / 0.983 | 0.626 / 0.621 | 0.627 / 0.621 |

Added RSS measures the sampled increase above each phase’s starting
point, which can include memory retained from earlier calls. Sampling
can miss short peaks. An IMDb response that adds only 0.22 MiB can
still copy millions of entries.

## Reproduce

Use the [v6 environment](benchatlas-v6/README.md#measure-the-wheels)
with Python 3.12.16, NumPy 2.3.5 and SciPy 1.18.1. Build separate
default-feature release wheels at
[`be936191`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/be936191155f9f702bde286d1de95f4dcc805da7)
and [`8600a63a`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/8600a63a5ab42cdf6d9738805c133bfb007f726c).
Use the latter checkout for the recorder. Set `OLD` and `NEW` to the
absolute installation paths. On an Apple M5 Pro we requested one
thread per engine, using 36 fresh workers in six rounds per case.
Each pair of rounds reversed the worker order. Each phase had one
untimed warm-up for RSS and five timed calls. The recording includes
360 public calls and 240 separate conversion calls on both clocks.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets news imdb --tol 1e-4 --three-way --check-bytecode \
  --profile-csr --rounds 6 --repeats 5 --baseline "$OLD" \
  --old-revision be936191155f9f702bde286d1de95f4dcc805da7 \
  --new-revision 8600a63a5ab42cdf6d9738805c133bfb007f726c \
  --verify-screen docs/research/benchatlas-v6/screen.jsonl \
  --output target/binary-counts.jsonl
```

To check the [published recording](binary-counts.jsonl) offline:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/binary-counts.jsonl \
  --csv counts.csv > counts.md
```

SHA-256: `150b11f6981580fb0dee39b2fb538b5a8ec0cdc60da2aecfe0b41a10730d38a1`
for the recording and
`2516e8e7dcee461a25c40b8277b08c883d25844b6cd0e4df1374f764b19af1b9`
for the CSV.
