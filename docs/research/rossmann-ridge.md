# Sparse Ridge: count column pairs once

On the [Rossmann holdout](https://dmoliveira.github.io/bench-atlas/datasets/rossmann/),
the design has 804,056 training rows and 3,382 columns. Each row stores
eight ones. The feature products have 172,634 nonzero entries instead
of 6.4 million entries in the training matrix. The new solver counts
these co-occurrences once and works on the smaller system. Its intercept
uses a rank-one correction, so centering does not expand the design.

The fast path handles tall, unweighted indicator inputs with one target.
The conditioning bound limits when it uses the normal equations.
The solve uses diagonal preconditioning and checks the recomputed residual
before accepting an answer. General sparse input, weak penalties and
explicit LSQR step budgets use the existing matrix-free solver.

## Results

[Recorded rounds and output checks](rossmann-ridge.jsonl). Apple M5 Pro,
one thread, CPython 3.12.16 and scikit-learn 1.10.0. Each cell is
**previous Rust / new Rust / scikit-learn**. The Rust revisions are
`1e6fea53` and `07598e40`; times are medians of four round medians.

| Case | Held-out error ↓ | Fit ms | Response ms | Peak worker MiB |
|---|---:|---:|---:|---:|
| Synthetic 12,000 × 248 · RMSE | .251569 / .251569 / .251569 | 11.77 / **.84** / 10.72 | .0114 / .0115 / .0367 | 63.0 / 63.0 / 120.2 |
| Synthetic 120,000 × 1,024 · RMSE | .248797 / .248797 / .248797 | 226.39 / **11.12** / 144.48 | .0120 / .0118 / .0369 | 98.5 / 107.6 / 153.8 |
| Rossmann · RMSPE | .187606 / .187606 / .187606 | 1,015.62 / **53.89** / 656.07 | .700 / .841 / .274 | 334.3 / 340.8 / 320.6 |

Rossmann fit was **18.8× faster** by the two medians, with paired speedups
of 16.7× to 24.5×. The previous Rust solver took 94 LSQR steps at `1e-10`.
In a separate phase check, Rust took about 8–10 ms to convert the CSR input.
The native fit with input conversion removed took about 1,406 ms
before the change and 44 ms with the co-occurrence solve. The whole API
times in the table include conversion.

Input and target hashes match the original Rossmann run. Prediction hashes
changed when the solver changed; maximum new Rust error against a separate
SciPy solve was below `3e-13` on each case. The older Rust fits at `1e-10`
were within `2e-8`. In an earlier same-solver recheck, the two prior Rust
builds gave identical output hashes and the order of their fit times flipped
relative to the December 18 screen. The repeated passes through the data
were the large cost on both builds.

## Reproduce the comparison

Use [the Python requirements](../../benchmarks/requirements.txt) with
`psutil==7.2.2`. Build and install the two release wheels in separate
directories. Set `OLD` and `NEW` to those installed package directories.
Check out the [recorded BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
and point `RUNNER` to that checkout.

```sh
PYTHONPATH="$NEW:$RUNNER/benchmarks" python benchmarks/benchatlas_sparse_ridge.py \
  --baseline "$OLD" --output target/sparse-ridge.jsonl
```

This runs the two fixed-seed synthetic workloads. To add Rossmann, install
`pandas==2.2.3` and `python-dateutil==2.9.0.post0` and pass `--atlas "$ATLAS"`.
The runner verifies the local archive, holds out the final 42 days and
reports RMSPE for positive sales. Use a fresh output filename.

The three engines receive the same buffers and a one-thread budget. Each
fit uses `alpha=1` and an unpenalized intercept. The scikit-learn fit uses
`solver="lsqr", tol=1e-10` to match the previous Rust tolerance; the default
in the [original study](benchatlas-746357ff/README.md) was `1e-4`.
The script reverses engine order within each pair of rounds, samples RSS
during warm-up and times three fits and responses per engine per round.
Response is for the entire query batch. RSS includes the Python runtime,
input buffers and model. Scoring and the independent SciPy solve happen
outside the worker measurements.
