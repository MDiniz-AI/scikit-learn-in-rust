# IsolationForest sampling on fixed holdouts

Python now accepts `bootstrap=False` to sample without replacement.
`True` preserves seeded fits and is the default when the keyword is omitted
or a pre-existing pickle has no setting. Python caps integer `max_samples`
at the training size in either mode. Both modes follow their native
[row and feature sampling paths](../../examples/anomaly_forest.md#does-the-storage-format-matter).

The [six recorded cases](isolation-sampling.jsonl) use the original
AnnThyroid and Shuttle splits and seeds 42–44, with 64 trees and up to
256 training rows per tree. Duplicate vectors stay in the same partition.
The trained forests see an unlabeled mixture. Only the sampling option
changes within either library. In Rust this changes both row draws and
the way features are tried at a split, so the effect cannot be attributed
to the row draws alone.

| Dataset | Rust with replacement | Rust without | scikit-learn with replacement | scikit-learn without |
|---|---:|---:|---:|---:|
| AnnThyroid | .307673 | .337275 | .333766 | .332548 |
| Shuttle | .975565 | .969933 | .970071 | .969340 |

Values are mean holdout average precision across the three splits.
With replacement, every Rust and scikit-learn score hash matches the
archived 64-tree recording. The Rust wheel was built from `0c33daf8`.
We also checked dense and CSR fits with missing values and loaded an
actual pickle from the previous wheel. Its scores, decisions, and labels
matched before and after a seeded refit.

## Replay

Use the [BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
and [the pinned dependencies and archive setup](benchatlas-746357ff/README.md#measure-again).

```sh
PYTHONPATH="$ATLAS_RUNNER/benchmarks" python benchmarks/benchatlas_isolation.py \
  "$ATLAS" --output target/isolation-sampling.jsonl
```
