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

## What if each tree sees half the columns?

On AnnThyroid, using three of six features raised Rust’s mean average
precision from **0.307673 to 0.364308** with replacement. All three
splits improved. On Shuttle, using four of nine features helped on just
one split. Its mean barely moved (0.975565 to 0.975576). The main
BenchAtlas comparison keeps all columns.

Each pair below is **full → half** holdout average precision (higher is
better). “With” and “without” refer to sampling rows with replacement.
The [new recording](isolation-subspaces.jsonl) first reproduces all 24
original score hashes. The only recipe change is `max_features=.5`.

| Split | Train / test | Rust with | Rust without | scikit-learn with | scikit-learn without |
|---|---:|---:|---:|---:|---:|
| AnnThyroid 42 | 5,744 / 1,456 | .285304 → .310974 | .354012 → .325951 | .331932 → .316393 | .321842 → .336247 |
| AnnThyroid 43 | 5,766 / 1,434 | .307204 → .393032 | .400180 → .412144 | .350106 → .365893 | .337060 → .354499 |
| AnnThyroid 44 | 5,758 / 1,442 | .330511 → .388919 | .257633 → .413330 | .319259 → .357359 | .338742 → .370742 |
| **AnnThyroid mean** | | .307673 → .364308 | .337275 → .383808 | .333766 → .346548 | .332548 → .353829 |
| Shuttle 42 | 39,278 / 9,819 | .977413 → .977225 | .976511 → .953651 | .984915 → .980295 | .985032 → .975571 |
| Shuttle 43 | 39,278 / 9,819 | .970213 → .979395 | .970216 → .978237 | .966294 → .976006 | .964887 → .975607 |
| Shuttle 44 | 39,278 / 9,819 | .979068 → .970107 | .963072 → .980325 | .959005 → .973046 | .958101 → .979510 |
| **Shuttle mean** | | .975565 → .975576 | .969933 → .970738 | .970071 → .976449 | .969340 → .976896 |

The [ordered column indices](../../examples/anomaly_forest.md#which-columns-can-each-tree-use)
matched scikit-learn 1.10.0 for every tree in both sampling modes. Rows
and splits can differ. The seeds change both the data partition and the
forest, so three splits cannot establish a universally better fraction.
This comparison measures ranking quality only.

To replay the new comparison, build the default release wheel from
[`d70e7457`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d70e74576f2f89e58c54d223a1ecb65d86c23872)
and run the [comparison script](../../benchmarks/benchatlas_isolation.py)
in the [pinned environment](benchatlas-v4/README.md#measure-the-wheels).

```sh
python benchmarks/benchatlas_isolation.py "$ATLAS" \
  --compare-half docs/research/isolation-sampling.jsonl \
  --output target/isolation-subspaces.jsonl
```

## Replay

Use the [BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
and [the pinned dependencies and archive setup](benchatlas-746357ff/README.md#measure-again).

```sh
PYTHONPATH="$ATLAS_RUNNER/benchmarks" python benchmarks/benchatlas_isolation.py \
  "$ATLAS" --output target/isolation-sampling.jsonl
```
