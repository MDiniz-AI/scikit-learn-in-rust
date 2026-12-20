# BenchAtlas v2: a fresh three-way comparison

[Interactive recording](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v2#results)
· [Original 35-dataset study](../benchatlas-746357ff/README.md)
· [Roadmap](https://github.com/dmoliveira/scikit-learn-in-rust/issues/588)

Version 2 reruns the 70 frozen cases and adds an independent NYC Yellow
Taxi duration workload. The runner checks the train, query and holdout
label hashes in the original screen before timing any of those 70 cases.
The new results are stored separately from the original recordings.

## Design

All engines receive the same float64 values, split and training-only
preprocessing. This is a one-round screen with a separate fit and
response warm-up followed by two timed calls per phase. Peak RSS is
sampled during the warm-up and includes the worker runtime, supplied
buffers, temporary storage and fitted model. The timed response covers
the entire query batch. Engine order varies by case; separate paired
studies reverse order to check whether a specific timing difference
repeats. The screen is descriptive and does not estimate timing variance
across independent rounds.

The full screen uses one thread requested per engine, release Rust
wheels and scikit-learn 1.10.0. It checks identical Rust output hashes
where the same arithmetic is expected, and checks complete signed
margins on RidgeClassifier along with its labels. For the revised Ridge
solvers it checks dense multi-output predictions against augmented
least squares and sparse indicator predictions against an independent
SciPy solve. Scikit-learn uses LSQR with `tol=1e-10` on Rossmann and
`sparse_cg` with `tol=1e-12` and a 2,000-step cap on Taxi. LSQR at
`tol=1e-12` still missed the Taxi prediction-error bound in a solver
check, whereas `sparse_cg` agreed within `3.76e-8` minutes. All three
Isolation Forests use row sampling with replacement;
scikit-learn used its default without replacement in the original screen.
Different libraries still draw different trees.

### Additional dataset: NYC Yellow Taxi

The [BenchAtlas protocol](https://dmoliveira.github.io/bench-atlas/datasets/taxi/)
holds out January 25–31, 2024. Training takes only pickups before
January 25 whose drop-off was also before that date. Trip duration in
minutes is the target. The model sees pickup zone, hour and weekday,
one-hot encoded from training rows. Drop-off time supplies labels and
the embargo; distance, fare, tips and all other post-trip measurements
are excluded from the features.

| Raw trips | Training | Holdout | Pickup outside January | Invalid duration or zone | Training embargo |
|---:|---:|---:|---:|---:|---:|
| 2,964,624 | 2,255,891 | 707,156 | 18 | 886 | 673 |

Valid trips have a positive duration of at most 24 hours and a positive
pickup zone. The zone-only training median scored **7.6404 min MAE**.
A second control used a training median by zone, hour and weekday/weekend
for cells with at least 30 trips, falling back to the zone median. It
scored **7.4136 min**. Neither control looks at holdout durations until
scoring. Their scores describe the features and prediction rule,
separate from cross-library Ridge timing.

### Coverage boundary

The original 35 workloads use all 12 prepared splits and 23 raw editions.
Taxi is the added raw edition. The other 14 catalog entries stay outside
the screen: Camelyon17, COCO, MSLR, MVTec, Speech Commands and Criteo Click
Logs lack a complete local evaluation split (the Click Logs shard is
not a time holdout); HIGGS, OTTO, RelBench, Criteo Uplift and RetailRocket
exceed this run's workload budget; GloVe, SIFT and RCV1 need separate
retrieval or multilabel protocols.

## Reproduce

Use Python 3.12, [the pinned benchmark dependencies](../../../benchmarks/requirements.txt),
`pandas==2.2.3`, `python-dateutil==2.9.0.post0`, `psutil==7.2.2` and
`pyarrow==23.0.1`. Put a local BenchAtlas checkout with verified archives
and prepared splits at `$ATLAS`. Install each release wheel separately:
the candidate in the active environment, the baseline at `$OLD`. Set
`OLD_REV` and `NEW_REV` to their source commits.

```sh
python benchmarks/benchatlas.py "$ATLAS" --suite local --tol 1e-4 \
  --three-way --baseline "$OLD" --check-ridge --rounds 1 --repeats 2 \
  --old-revision "$OLD_REV" --new-revision "$NEW_REV" \
  --verify-screen docs/research/benchatlas-746357ff/screen.jsonl \
  --output target/benchatlas-v2.jsonl
```

Use `--suite comparable` for the original 35 datasets without the optional
Parquet dependency. Use `--datasets` for targeted rechecks and
`--profile-csr` to measure CSR construction separately from fit and
response. The archived data contains timings, scores and hashes.
