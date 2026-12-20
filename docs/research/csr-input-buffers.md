# Widen large CSR indices directly into Rust

Python used to convert the row offsets and column indices to NumPy
`uintp`, then copy those arrays into the Rust input. The new path widens
ordinary signed SciPy indices into the owned Rust buffers when the
offsets and indices have at least 2²¹ entries between them. Smaller and
unusual inputs use the NumPy conversion. Sparse canonicalization still
happens before the handoff.

Rust checks row offsets before slicing. A strictly increasing row only
needs its last index checked against the column count, so construction
doesn't scan all column indices twice. Checked conversions cover values
that don't fit in `usize` and negative indices in matrices with unusually
wide column counts. Stored NaNs are still accepted only by the missing
input constructor.

## Paired release-wheel comparison

The [raw trials](csr-input-buffers.jsonl) use the original BenchAtlas
splits and verify each prepared input and holdout hash. The baseline
wheel was built at `b872b275`, whose package sources match `main` at
`37cf05a8`; the candidate was built at `3f8f8ad2`. Eight rounds reverse
the engine order within each pair, with three timed calls per phase and
one thread requested per engine on an Apple M5 Pro.

**Peak worker RSS fell by 48.1 MiB on Rossmann and 27.6 MiB on IMDb.**
The ranges across rounds were disjoint: 341.0–344.2 vs. 292.1–296.1 MiB
and 219.1–222.7 vs. 192.6–195.1 MiB respectively. The smaller News
buffers use the old conversion and peak memory barely moved.

Each triple is previous Rust / new Rust / scikit-learn 1.10.0. Times
are medians of round medians in milliseconds. Response covers the whole
query set. RSS is the largest warm-up sample across both phases, including
the worker, inputs and fitted model. Sampling can miss brief allocations.

| Case · train / query rows | Score (all three) | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| Rossmann Ridge · 804,056 / 46,830 | 0.187606 RMSPE ↓ | 85.147 / 84.939 / 1,838.551 | 1.321 / 1.219 / 0.579 | 344.2 / 296.1 / 321.0 |
| IMDb MultinomialNB · 25,000 / 25,000 | 0.818960 accuracy ↑ | 9.995 / 9.346 / 7.134 | 21.919 / 22.020 / 15.725 | 222.7 / 195.1 / 191.8 |
| 20 Newsgroups MultinomialNB · 11,314 / 7,532 | 0.671604 macro F1 ↑ | 6.058 / 5.007 / 9.608 | 6.827 / 6.845 / 5.359 | 117.4 / 117.3 / 159.3 |

Both Rust wheels produced byte-identical predictions and probability
matrices. The largest Rossmann discrepancy against the independent sparse
solve was 1.99e-13 for Rust and 2.01e-8 for scikit-learn. Both text
probability matrices agreed with scikit-learn within 3.35e-13.

The separate conversion probe times `_features` on already-prepared CSR
inputs. The last two columns give the range of previous/new time ratios
for **whole calls**, with the count of faster rounds in parentheses.

| Case | Train conversion ms | Query conversion ms | Fit ratio | Response ratio |
|---|---:|---:|---:|---:|
| Rossmann | 12.387 → 10.325 | 0.687 → 0.681 | 0.67–1.24 (5/8) | 0.71–1.55 (3/8) |
| IMDb | 5.438 → 4.613 | 5.297 → 4.275 | 0.88–1.56 (4/8) | 0.86–1.39 (4/8) |
| News | 1.299 → 1.102 | 0.848 → 0.654 | 0.84–1.38 (5/8) | 0.74–1.19 (5/8) |

Only the Rossmann training matrix and the two IMDb matrices cross the
size threshold. The [earlier prototype](benchatlas-v2/csr-gated-paired.jsonl)
lost all four Rossmann fit rounds. With the revised validation, that
pattern did not repeat. Timing differences still change sign, including
on the small control. The evidence supports a memory saving; it does
not establish a reliable end-to-end speedup.

## Replay

Use the [BenchAtlas v2 environment](benchatlas-v2/README.md#rerun-from-source),
with the baseline release wheel installed at `$OLD` and the candidate
installed in the active environment.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets rossmann news imdb \
  --tol 1e-4 --three-way --baseline "$OLD" --check-ridge --profile-csr \
  --old-revision b872b275 --new-revision 3f8f8ad2 --rounds 8 --repeats 3 \
  --verify-screen docs/research/benchatlas-746357ff/screen.jsonl \
  --output target/csr-input-buffers.jsonl

python3 benchmarks/benchatlas_report.py docs/research/csr-input-buffers.jsonl
```
