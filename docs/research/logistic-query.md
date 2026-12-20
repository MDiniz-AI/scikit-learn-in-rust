# Logistic predictions: how much memory does a query add?

[Explore Santander](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=query#results)
· [Combined changes](logistic-query.jsonl)
· [Python change alone](logistic-query-wrappers.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/640)

Answering 40,000 Santander queries added **4.77 MiB** at the median,
down from **61.39 MiB**. The peak for the whole worker fell much less:
694.0 → 636.2 MiB. Most of the memory was already resident after training.
Scikit-learn still used 197.5 MiB less at peak and answered faster in all
six rounds.

Two changes work together. Rust checks the scores for nonfinite values
instead of scanning large, contiguous inputs twice. Python copies at most
4 MiB of dense float64 rows per call, or one row if it is wider. Together
they beat previous Rust on **19 of 24** large responses. On the same
native extension, copying in blocks alone won only **5 of 24**.

## Six rounds on each holdout

Triples are **previous Rust / new Rust / scikit-learn**. Each response
returns both class probabilities for every query. Times are medians of
six round medians. Extra RSS is the median increase above memory sampled
just before prediction. Peak RSS is the largest sample from either phase
in any round. Memory includes the interpreter, inputs and model.

| Dataset · train / query × features | Fit ms | Response ms | Extra RSS MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Santander · 160,000 / 40,000 × 200 | 126.191 / 114.203 / 54.500 | 3.647 / 2.747 / 1.634 | 61.39 / 4.77 / 0.08 | 694.0 / 636.2 / 438.7 |
| Porto Seguro · 476,169 / 119,043 × 57 | 244.202 / 269.991 / 167.482 | 4.098 / 3.727 / 2.951 | 53.40 / 5.69 / 2.02 | 610.0 / 563.0 / 400.5 |
| Adult · 32,561 / 16,281 × 108 | 64.301 / 66.908 / 39.725 | 0.939 / 0.852 / 0.618 | 13.67 / 4.95 / 0.03 | 151.0 / 141.5 / 161.1 |
| Credit Card Fraud · 227,845 / 56,962 × 30 | 114.714 / 115.046 / 72.533 | 1.044 / 0.957 / 0.703 | 13.30 / 4.99 / 0.33 | 225.1 / 205.5 / 204.5 |
| Breast Cancer · 455 / 114 × 30 | 0.396 / 0.381 / 3.139 | 0.008 / 0.007 / 0.107 | 0.27 / 0.29 / 0.03 | 68.1 / 67.9 / 119.8 |

Peak worker RSS and incremental query RSS both fell in every large
Rust pair. Breast Cancer fits in a single block. Scikit-learn won 23 of
24 large fits and 23 of 24 large responses. The two Rust builds follow
the same training code, yet Porto fit took longer in five of six pairs
(4.6% median paired increase). The control below also shows why timing
comparisons should stay within a recording.

### Do the scores agree?

Both Rust wheels returned the same **464,800 probabilities** on 232,400
queries. All three engines reproduced their own [v4](benchatlas-v4/README.md)
outputs and step counts. The pairs below compare **Rust / scikit-learn**.
Fraud had the largest difference in an individual probability (0.1300).

| Dataset | Primary score ↑ | Log loss ↓ | L-BFGS steps |
|---|---:|---:|---:|
| Santander | ROC AUC 0.859873 / 0.859862 | 0.232775 / 0.232782 | 8 / 8 |
| Porto Seguro | Gini 0.251322 / 0.251319 | 0.152748 / 0.152748 | 14 / 14 |
| Adult | ROC AUC 0.904374 / 0.904367 | 0.319707 / 0.319680 | 30 / 33 |
| Credit Card Fraud | Average precision 0.737544 / 0.740412 | 0.003119 / 0.003090 | 18 / 22 |
| Breast Cancer | ROC AUC 0.996032 / 0.996032 | 0.077265 / 0.077265 | 20 / 20 |

## What does blocking cost?

The [second recording](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=blocks#results)
compares the two Python wrappers on a byte-identical native extension
with the new score check. Both Rust builds use the same training method.
The savings columns take the median of `1 − new / old` within rounds.
The range is the smallest and largest response ratio `old / new` in
the combined comparison.

| Dataset | Combined savings (range) | Block-only response ms · full → blocked | Block-only savings | Block-only extra RSS MiB · full → blocked |
|---|---:|---:|---:|---:|
| Santander | 22.7% (1.06–1.57×) | 4.426 → 4.903 | −12.8% | 61.37 → 4.43 |
| Porto Seguro | 15.7% (0.95–1.51×) | 4.324 → 4.377 | −9.0% | 52.92 → 5.28 |
| Adult | 21.2% (1.00–2.10×) | 0.996 → 1.088 | −9.2% | 13.67 → 4.72 |
| Credit Card Fraud | 6.9% (0.87–1.35×) | 0.982 → 1.087 | −10.7% | 13.30 → 4.38 |

The [synthetic screen](logistic-blocks-python.jsonl) tested 256 KiB,
1 MiB, 2 MiB and 4 MiB on five shapes before the holdout comparison.
All scores matched. At 256 KiB, Fraud took 107% longer within pairs.
At 1 MiB, Santander added only 2.19 MiB but took 12.5% longer. We chose
4 MiB to limit the number of calls and still leave room for the returned
array. A separate native scratch-buffer pilot lost all four 4 MiB pairs
on each binary shape and CoverType. Its unblocked control also slowed,
so the pilot cannot isolate the source of that loss.

### Memory that remains

The [Python wrapper](../../python/sklearn_rust/linear_model.py) converts
each dense block separately. It allocates the final output once and
preserves the label order, dtype and shape for `predict`, `predict_proba`,
`predict_log_proba` and `decision_function`, including `LogisticRegressionCV`.
The input budget excludes the output, dtype conversion buffers and any
initial conversion of array-like inputs. Sparse queries stay sparse.

The [native scorer](../../src/linear_model/logistic.rs) visits every
feature in a dense dot product, even at zero slopes. NaN or infinity
therefore makes a score nonfinite. On failure it checks the inputs to
distinguish invalid values from finite inputs that overflowed. Short,
strided and sparse paths keep their input checks. Across 24 fitted models
per thread budget (one and four), all 54,982,516 checked values matched
single-call scoring, including noncontiguous inputs and short tails.

Training still takes a full owned snapshot before releasing the Python
GIL. On Santander, median pre-query RSS was 624.69 MiB for new Rust and
431.32 MiB for scikit-learn. Releasing a matrix does not require the
allocator to return those pages to the OS immediately. RSS alone cannot
separate retained pages from live allocations. Sampling covers a separate
warm-up and can miss short peaks.

[Training snapshot experiments](logistic-snapshot.md) tested whether
sharing repeated feature values could shrink that copy. Reconstructing
the rows repeatedly cost more CPU on several inputs.

## Reproduce

Use the [v4 environment and datasets](benchatlas-v4/README.md) and
default-feature release wheels. Run from `781689cf` with that wheel active.
Install `a775c36b` under `$PREVIOUS` and `d592cd53` under `$UNBLOCKED`.
For the second run, build the latter two query variants (`d592cd53` and
`781689cf`) with the same native artifacts. `--wrappers-only` requires
identical extension hashes and different installed Python source hashes.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets santander porto adult fraud cancer \
  --models linear --tol 1e-4 --three-way --rounds 6 --repeats 3 --baseline "$PREVIOUS" \
  --old-revision a775c36b27490a17e51a76ad1f6314d4fc5fa3c9 \
  --new-revision 781689cfb1acec459188b51cde8f554359055875 \
  --verify-screen docs/research/benchatlas-v4/screen.jsonl --output query.jsonl
python benchmarks/benchatlas.py "$ATLAS" --datasets santander porto adult fraud cancer \
  --models linear --tol 1e-4 --three-way --rounds 6 --repeats 3 --baseline "$UNBLOCKED" \
  --wrappers-only --old-revision d592cd53270914873160a8384db76ea892a31749 \
  --new-revision 781689cfb1acec459188b51cde8f554359055875 \
  --verify-screen docs/research/benchatlas-v4/screen.jsonl --output blocks.jsonl
python3 -S benchmarks/benchatlas_report.py query.jsonl --csv query.csv
python3 -S benchmarks/benchatlas_report.py blocks.jsonl --csv blocks.csv
```

Each recording has 90 fresh workers, 540 timed calls and no warnings.
Adjacent rounds reverse engine order. One thread per engine, Apple M5 Pro,
Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.10.0, psutil 7.2.2
and rustc 1.100.1. The supplied splits and training-only preprocessing
stay fixed, including the time boundary for Fraud. For the original
100-worker synthetic screen, activate `a775c36b` and run
`python benchmarks/benchatlas_logistic_blocks.py --output synthetic.jsonl`
from `781689cf`.
