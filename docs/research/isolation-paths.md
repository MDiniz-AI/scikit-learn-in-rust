# How much faster can Isolation Forest score a batch?

[Explore six splits](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=paths#results)
· [Full batches](isolation-paths.jsonl) · [One to 1,024 rows](isolation-paths-batches.jsonl)
· [Feature sampling study](isolation-sampling.md)

Scoring 9,819 Shuttle rows took **13.88 ms instead of 45.79 ms** on
seed 42. Scikit-learn took **35.96 ms** and had the better average
precision on that split. All 33,789 Rust scores were identical to the
previous wheel. The improvement starts at 128 rows. A single query
still took about 5 µs.

## Six fixed splits

We kept identical input vectors together when assigning an 80/20 split
by unique vector. Training used the unlabeled mixture. Each of the
64 trees sampled 256 rows with replacement, using all features. All
engines used automatic contamination. Higher average precision (AP)
is better. Each AP pair is **both Rust wheels / scikit-learn 1.10.0**.
Matching seeds and sampling policy across libraries does not imply
matching trees.

Cost triples are **previous Rust / new Rust / scikit-learn**. Times
are medians of six round medians and cover the full fit or query set.
Peak is the maximum sampled worker RSS across rounds and phases.

| Dataset · seed · train / query | AP ↑ | Fit ms ↓ | Response ms ↓ | Peak MiB ↓ |
|---|---:|---:|---:|---:|
| AnnThyroid · 42 · 5,744 / 1,456 | 0.285304 / 0.331932 | 1.258 / 1.224 / 127.585 | 5.958 / 1.734 / 10.150 | 63.8 / 63.9 / 128.7 |
| AnnThyroid · 43 · 5,766 / 1,434 | 0.307204 / 0.350106 | 1.266 / 1.303 / 90.928 | 5.865 / 1.693 / 10.223 | 63.7 / 63.8 / 129.2 |
| AnnThyroid · 44 · 5,758 / 1,442 | 0.330511 / 0.319259 | 1.507 / 1.407 / 72.273 | 6.645 / 1.668 / 8.743 | 63.5 / 64.0 / 129.0 |
| Shuttle · 42 · 39,278 / 9,819 | 0.977413 / 0.984915 | 1.559 / 1.763 / 75.251 | 45.788 / 13.878 / 35.957 | 69.9 / 70.7 / 137.9 |
| Shuttle · 43 · 39,278 / 9,819 | 0.970213 / 0.966294 | 1.750 / 1.679 / 80.847 | 54.373 / 13.251 / 38.863 | 70.1 / 70.5 / 137.1 |
| Shuttle · 44 · 39,278 / 9,819 | 0.979068 / 0.959005 | 1.575 / 1.507 / 107.835 | 43.188 / 12.530 / 41.252 | 70.0 / 70.1 / 137.2 |

New Rust responded faster in **36 of 36 pairs against each comparator**.
For each split we took the median of `1 − new / previous` within
rounds. The median of those six savings was **72.9%**. Ratios below
are comparator time divided by new time within rounds. Ranges show
how much the host varied, especially on Shuttle seed 43.

| Case | Time saved vs previous | Previous / new (range) | scikit-learn / new (range) |
|---|---:|---:|---:|
| AnnThyroid 42 | 73.1% | 3.72× (3.03–3.82) | 5.84× (4.38–11.73) |
| AnnThyroid 43 | 72.3% | 3.61× (3.10–4.82) | 5.82× (5.40–7.53) |
| AnnThyroid 44 | 75.7% | 4.11× (2.52–7.19) | 4.96× (4.62–8.23) |
| Shuttle 42 | 72.7% | 3.68× (2.66–7.87) | 2.61× (2.16–3.29) |
| Shuttle 43 | 75.9% | 4.21× (1.89–14.12) | 3.08× (1.41–14.49) |
| Shuttle 44 | 71.7% | 3.54× (2.94–4.65) | 3.04× (2.72–5.53) |

The new wheel trained faster in 16 of 36 pairs against previous Rust
and had lower peak RSS in 14. Its highest sampled RSS per split rose
by 0.11–0.75 MiB. Against scikit-learn, Rust trained faster and had a
lower peak in all 36 pairs. Each library led on three AP scores.

## Where does batching help?

For each split we timed the first 1, 32, 127, 128, 256 and 1,024 rows
of the same queries. Each fresh worker fit once and verified the full
score hash. At each size it checked a warm-up, timed 15 calls and
compared every result with the corresponding slice of the full scores.
All **9,720 timed calls** matched. These are repeated, warm requests
for the same rows, including Python input handling.

Times in **µs per call** take medians over calls, then rounds, then
splits. The final column counts faster responses in 36 pairs.

| Rows | Previous Rust | New Rust | scikit-learn | Wins vs previous / scikit-learn |
|---:|---:|---:|---:|---:|
| 1 | 4.98 | 5.08 | 2,827.06 | 15 / 36 |
| 32 | 113.47 | 114.74 | 2,940.12 | 18 / 36 |
| 127 | 466.34 | 468.15 | 3,300.98 | 16 / 36 |
| 128 | 448.95 | 157.14 | 3,327.69 | 36 / 36 |
| 256 | 957.28 | 291.14 | 3,702.97 | 36 / 36 |
| 1,024 | 4,025.87 | 1,140.38 | 6,385.12 | 36 / 36 |

Short requests still walk one row at a time. At 128 rows, Rust switches
to visiting each tree for a block of up to 1,024 queries. The timing
discontinuity shows the effect of that choice. It does not establish
the best threshold for other forests, widths or storage formats.

## Keeping the same score

Two fixed arrays hold row indices (16 KiB on this host). A split sends
queries to opposite ends of the other array. Each occupied leaf adds
its depth and size correction to all rows that reached it. Each row
still sees the trees in order, with the original missing-value rules
and rounding for each sampling mode.

An early prototype reused row indices between trees. Leaves that ended
at different depths left incomplete lists in both arrays. With three
training values, two trees and 128 repeating queries, 56 scores were
wrong. We excluded that version from timing. The corrected traversal
starts every tree with the full block. The [native counterexample](../../tests/anomaly_forest.rs)
and [Python offset tests](../../tests/test_isolation_forest.py) check
uneven depths, ties, missing values and partial blocks.

At one and four Rayon threads, 96 differential models matched the
previous wheel across 73,904 queries per thread setting. Dense,
column-major and CSR scores matched short independent walks bit for
bit. The sampling checks covered another 112 configurations, 784
ordered feature draws against scikit-learn, two older call signatures
and a saved model. The fitted format is unchanged.

## Reproduce

Use the [v5 environment](benchatlas-v5/README.md#measure-the-wheels)
and checked-hash wrapper caches. Build separate release installations
at [`58fdd635`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/58fdd63583d8acd680381343c1a6b5de8916e24d)
and [`756ac279`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/756ac279037314af83c943734712a2150c02cd04).
Run from [the study checkout](https://github.com/dmoliveira/scikit-learn-in-rust/tree/215069c0d103c5c23e0d3f64f0119a502020cd5b/benchmarks).
The full-batch runner is byte-identical to v5. Set `OLD`, `NEW` and
`ATLAS` to absolute paths as in that guide.

```sh
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
python -B benchmarks/benchatlas.py "$ATLAS" --datasets thyroid shuttle \
  --tol 1e-4 --rounds 6 --repeats 3 --baseline "$OLD" --three-way --check-bytecode \
  --old-revision 58fdd63583d8acd680381343c1a6b5de8916e24d \
  --new-revision 756ac279037314af83c943734712a2150c02cd04 \
  --verify-screen docs/research/benchatlas-v5/screen.jsonl \
  --output target/isolation-paths.jsonl
python -B benchmarks/benchatlas_path_batches.py "$ATLAS" target/isolation-paths.jsonl \
  --baseline "$OLD" --output target/isolation-paths-batches.jsonl
python3 -S benchmarks/benchatlas_report.py docs/research/isolation-paths.jsonl \
  --csv target/isolation-paths.csv
```

Apple M5 Pro, one thread per engine. Each shuffled engine order was
followed by its reverse. The full comparison used 108 fresh workers
and 648 timed calls without warnings. Each worker sampled RSS during
a warm-up per phase, then timed three calls. RSS includes inputs and
the interpreter. Sampling can miss short peaks. Both Rust wheels used
identical Python sources. All three engines reproduced their v5 hashes.

Recording SHA-256:

- [Full](isolation-paths.jsonl): `f9c157f34382813f3a39b2cb8b28226e2b6a8a628e79c805a43a362c18770ce6`
- [Prefixes](isolation-paths-batches.jsonl): `b325b675888f8dc186e63e86914899dad2ee93339f7b889c0fa85e9f92bc3175`
