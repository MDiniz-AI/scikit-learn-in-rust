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

## Reproduce the timings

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
