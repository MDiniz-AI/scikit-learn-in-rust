# Tall dense Ridge: factor the features once

On [Fashion-MNIST](https://dmoliveira.github.io/bench-atlas/datasets/fashion/),
`RidgeClassifier` solves for ten signed class targets with the same
60,000 × 784 design. The regularization makes it possible to factor
the smaller feature system once, then reuse the factor for each target.
The solve builds the products in centered blocks, without keeping the
left singular vectors or another full centered design.

The guard requires a positive penalty of at least
`sqrt(eps) * trace(AᵀA)`, where `A` is the centered, weighted design.
The trace bounds its largest squared singular value, and the penalty
bounds the smallest eigenvalue of the penalized system. Small, wide
and weakly regularized problems can still use the SVD.

On macOS, the large dense path uses Accelerate's symmetric rank-k
product. It computes only the lower triangle read by Cholesky.
The portable path uses ndarray multiplication. Both center the blocks
before multiplying and use the same fit objective and intercept.

## Fashion-MNIST: 182× faster fit

[Four paired rounds](tall-dense-fashion.jsonl) on an Apple M5 Pro with
one thread requested per engine. Each value is the median of the round
medians, or the highest sampled peak for RSS. Previous Rust is `07598e40`;
new Rust is `3bc462cc`. Both are release Python extensions.

| Metric | Previous Rust | New Rust | scikit-learn 1.10.0 |
|---|---:|---:|---:|
| Accuracy ↑ | .8112 | .8112 | .8112 |
| Fit, ms ↓ | 43,093.83 | **236.93** | 229.51 |
| Response, ms ↓ | 12.03 | 10.26 | 3.24 |
| Peak worker RSS, MiB ↓ | 1,638.2 | 921.8 | 1,293.9 |

Fit speedups in the individual rounds ranged from **151× to 235×**.
Every Rust label matched. The largest change in any signed margin was
`3.65e-11`. The input and holdout hashes match the original study.
The largest gain is in training: scikit-learn still responds in less
time, and the same fit on a different platform can take a different path.

In a separate phase probe, creating the Rust input took around 11 ms.
An independent implementation of the 128-row block algorithm spent
about 109 ms on the symmetric product, 27 ms on means and centering,
and 7 ms on the target product. Factorization and the target solve
each took under 1 ms in that probe. Those phase measurements describe
the probe, separate from the full-worker results above.

### Compare with the earlier optimization

The [second recording](tall-dense-controls.jsonl) replaces the previous
main build with the portable experimental build `746357ff`. It uses
four rounds of three timed calls on the original held-out splits.
The scores in these three cases were unchanged between the Rust builds.

| Classifier | Fit ms · experiment / new Rust / scikit-learn | Rust fit speedup |
|---|---:|---:|
| Fashion-MNIST | 1,784.08 / 233.93 / 209.90 | 7.63× |
| CIFAR-10 | 102.59 / 26.94 / 26.67 | 3.81× |
| OGBN-Arxiv | 115.93 / 58.72 / 39.09 | 1.97× |

Arxiv response went from 14.40 to 15.35 ms, compared with 5.05 ms for
scikit-learn. The five ESC-50 folds also preserved Rust labels. For
Energy and M5, the new predictions passed the independent augmented
solve check, with a maximum error below `1.8e-11`.

## Reproduce the timings

Regenerate the comparison without either wheel or any data:

```sh
python3 benchmarks/benchatlas_report.py docs/research/tall-dense-fashion.jsonl \
  --old 07598e40 --new 3bc462cc --csv fashion-ridge.csv
```

Build the two release wheels separately. Install the previous wheel in
`$OLD` and the candidate in the active environment. Use the
[BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
and its [dependency and data setup](benchatlas-746357ff/README.md#measure-again).

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets fashion --tol 1e-4 \
  --three-way --baseline "$OLD" --check-ridge --rounds 4 --repeats 2 \
  --output target/fashion-ridge.jsonl
```

The feature matrix holds the original float64 pixels divided by 255.
The worker times a complete fit and a complete 10,000-image response.
Dataset verification and preparation are outside the timers. Fit includes
the Python-to-Rust input conversion. Peak RSS covers the worker runtime,
inputs and model. Engine order is reversed within each pair of rounds.
The comparison checks every predicted label and every signed margin
between the two Rust builds.
