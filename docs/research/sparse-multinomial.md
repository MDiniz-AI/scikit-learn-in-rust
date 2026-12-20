# Sparse MultinomialNB: keep a feature's class weights together

For each stored term in a query, `MultinomialNB` adds one contribution to
each class score. The fitted log probabilities now store those class
weights next to each other. The query loop still visits the same terms in
the same order and skips stored zeros, including with `alpha=0`.
The table still has one value per class and term. There is no second
packed copy, and a saved model rebuilds the table from its counts.

## Results

[Four paired rounds, five calls per phase](sparse-multinomial.jsonl) on
an Apple M5 Pro, with one thread requested. The release wheels were built
from `3bc462cc` and `33668336`; Python was scikit-learn 1.10.0. Triples
read previous Rust / new Rust / scikit-learn. Times are medians of round
medians. RSS is the highest sampled worker peak.

| Holdout | Quality | Fit, ms | Full response, ms | Peak RSS, MiB |
|---|---|---:|---:|---:|
| 20 Newsgroups · 7,532 queries | .671604 macro F1 | 9.83 / 9.63 / 24.31 | **52.47 / 15.54** / 13.73 | 131.5 / 131.9 / 163.2 |
| IMDb · 25,000 queries | .818960 accuracy | 12.45 / 13.29 / 12.36 | 28.68 / 28.85 / 26.02 | 235.5 / 235.3 / 192.5 |

News response improved **3.38×**, with paired speedups of 2.66× to
4.06×. Running the same candidate twice gave ratios of 0.88× to 1.34×.
The timed CSR construction was about 1.25 ms in both builds; native
prediction on prepared CSR went from 40.94 to 12.57 ms. News has 20 classes
and 650,992 stored query values. With two classes and 3,320,908 stored
values, IMDb's paired ratios crossed 1. The historical 14.83 ms News
baseline came from a separate recording; the speedup above uses only the
new paired trials.

| Synthetic query shape | Rust fit, ms · previous / new | Response, ms · previous / new / Python |
|---|---:|---:|
| 2 classes, 4,096 terms, 32 stored per row | 0.42 / 0.33 | 1.51 / 1.21 / 1.13 |
| 20 classes, 4,096 terms, 32 stored per row | 1.49 / 1.58 | 6.70 / 3.37 / 3.00 |
| 20 classes, 39,424 terms, 32 stored per row | 3.58 / 3.79 | 14.34 / 8.86 / 7.76 |
| 20 classes, 39,424 terms, 128 stored per row | 3.46 / 4.92 | 51.71 / 24.38 / 28.40 |

Both Rust builds produced identical probabilities and log loss on all
six cases. Held-out log loss was 1.134386 on News and 0.421364 on IMDb.
All three engines agreed on every label; the largest probability gap
against scikit-learn was `8.50e-13` across the six cases. The real train
and holdout input hashes match the original study.

## Reproduce

To regenerate the comparison from the raw trials:

```sh
python3 benchmarks/benchatlas_report.py docs/research/sparse-multinomial.jsonl \
  --old 3bc462cc --new 33668336 --csv multinomial.csv
```

Use the [pinned BenchAtlas runner at `a6061a71`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
and its [environment and data instructions](benchatlas-746357ff/README.md#measure-again).
Put its `benchmarks` directory on `PYTHONPATH`, install the candidate in
the active environment, and install the previous wheel in `$OLD`.

```sh
PYTHONPATH="$ATLAS_RUNNER/benchmarks" python benchmarks/benchatlas_sparse_nb.py \
  --baseline "$OLD" --atlas "$ATLAS" --output target/multinomial.jsonl
```

Omit `--atlas` to run only the four synthetic controls. Each has 2,000
training rows and 4,096 queries; they vary class count, vocabulary width
and stored terms per query one at a time. Their labels are generated for
parity checks. The real holdouts come from the original News and IMDb
study; the runner checks class order, all probabilities, predicted labels,
and a dense sample of queries. It also checks an empty row and a nonempty
count tie with `alpha=0.1`.

Each round uses fresh processes, including an extra slot for the
candidate wheel to measure same-build variation. Worker order is reversed
in each pair. Whole-call `predict_proba` includes conversion. The separate
profiles time Rust CSR construction (including index and finite-value
checks) and native prediction on prepared CSR (including domain validation,
score accumulation and probability normalization). Profile phases have
their own warm-ups and are not added to estimate response latency.
Peak RSS comes from the fit and full-response warm-ups and includes the
worker runtime and inputs.
