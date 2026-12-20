# California Housing: a smaller forest with local prices

The 16-tree model reduced holdout RMSE from **$56,490 to $45,224**
on the supplied random split. The original scikit-learn forest scored
$55,111 and its smaller forest with the same new features scored $45,349.
The main gain came from the recipe: both Rust builds returned exactly
the same predictions for each forest. A $124 difference between libraries
on one split and seed does not establish a general ranking.

This is a follow-up to the [32-tree recording](benchatlas-v2/screen.jsonl).
The original result was known. We selected the new recipe on training
folds, [recorded that choice](https://github.com/dmoliveira/scikit-learn-in-rust/issues/615#issuecomment-7882914215)
and then scored it on the same 4,128 held-out rows. No holdout prices
were used to build features, choose a scale or tune the tree budget.

## What changes when a location is new?

None of the test rows duplicate an entire training row, but many share
the same recorded longitude and latitude. The new model improved on both
groups, with the larger reduction at previously observed coordinates.

| Test coordinates | Rows | Rust RMSE, original → local | scikit-learn RMSE, original → local |
|---|---:|---:|---:|
| Present in training | 2,250 | $56,853 → $42,615 (−25.0%) | $54,802 → $42,699 |
| Absent from training | 1,878 | $56,053 → $48,165 (−14.1%) | $55,479 → $48,332 |
| All | 4,128 | $56,490 → $45,224 (−19.9%) | $55,111 → $45,349 |

An unseen coordinate can still be close to observed homes. This test
measures interpolation within California. A location-disjoint split
would be needed to measure performance in new regions.

## How the price map works

Start with longitude, latitude, median age, rooms per household, people
per household, household count and median income. All seven inputs are
complete. The new model does not use the imputed bedroom count or the
one-hot ocean categories. Both were part of the original 13-column design.

1. Fit a straight line from median income to price on the reference
   rows. Subtract that fitted trend from each reference price.
2. Distribute each residual and its weight to the four surrounding grid
   points by bilinear interpolation. Estimate local prices on grids with
   spacings of 0.20°, 0.04° and 0.02°, starting at (−125°, 32°).
3. At a query, interpolate the residual total and weight from the same
   four corners. Add one observation at the coarser estimate and divide
   by the interpolated weight plus one. Empty neighborhoods inherit the
   coarser estimate, with zero residual as the initial fallback.
4. Add the income trend back. Give the forest one price estimate per
   scale plus the finest grid's support. The local model has 11 columns.

The training rows are themselves queries for this procedure. We split
each fitting set into five inner folds (seed 42). For each fold, only
the other four contribute prices to its trend and grids. Validation and
test queries use a map built from the entire corresponding fitting set.
The runner changes all prices in one excluded fold by $1 million and
checks that the fold's own features remain byte-identical.

## Selection inside the 16,512 training rows

We compared three recipes on the same five shuffled outer folds (seed
615). Each used Rust Extra Trees with 16 trees, maximum depth 16, at
least two samples per leaf and seed 42. The two spatial recipes repeat
the inner cross-fitting inside every outer training partition.

| Validation fold | Household ratios | Two grids | Three grids |
|---|---:|---:|---:|
| 1 | $53,038 | $44,870 | $44,690 |
| 2 | $53,253 | $45,451 | $44,970 |
| 3 | $55,916 | $47,449 | $46,449 |
| 4 | $54,970 | $47,948 | $47,419 |
| 5 | $55,494 | $46,759 | $46,107 |
| Mean RMSE | $54,534 | $46,495 | **$45,927** |

The finest grid helped in every fold. The baseline uses 32 trees,
maximum depth 16 and a minimum leaf size of one. The final comparison
changes features and tree budget together; it does not isolate the
effect of any one change.

## Six paired rounds

The [raw trials](housing-neighborhood.jsonl) compare previous Rust
(`e7fcd04f`), new Rust (`5af0bd02`) and scikit-learn 1.10.0, in that
order within each cell. Times are medians of round medians in ms.
Each round used fresh workers for all six combinations and reversed
their order in the next round. Each worker ran a warm-up and three
timed calls per phase on an Apple M5 Pro, one thread per engine.

| Recipe | Fit ms | Full response ms | Peak worker MiB |
|---|---:|---:|---:|
| Original | 809.299 / 868.599 / 646.132 | 30.778 / 20.579 / 36.805 | 129.5 / 129.4 / 183.2 |
| Local | 512.885 / 868.119 / 431.135 | 17.017 / 11.591 / 14.242 | 118.7 / 118.7 / 157.4 |

On the new wheel the local recipe won 4/6 fit, 4/6 response and 5/6
memory comparisons. Median fit times were nearly tied. Individual
local fits ranged from 257 to 2,855 ms, while original fits ranged
from 630 to 4,100 ms. The paired fit ratios ranged from 0.68 to 3.03.
The clocks varied more than the quality result.

Both recipes start from the same verified BenchAtlas buffers. The
common CSV conversion, train-median imputation, ocean encoding,
selection and scoring are outside the clocks. Fit includes the new
ratios, all inner folds, the full reference map and forest fitting.
Response includes map lookup for all 4,128 queries. Peak RSS is the
maximum worker sample during fit or response warm-up, including
runtime, inputs and model. Importing scikit-learn for the common
runner affects RSS, so compare memory within this experiment.

## Replay

Use the [v2 environment](benchatlas-v2/README.md#rerun-from-source)
with `e7fcd04f` installed at `$OLD` and `5af0bd02` in the active
environment. The [runner](../../benchmarks/benchatlas_housing.py)
checks the supplied input and truth hashes, all three original
prediction hashes, both Rust builds' complete outputs, and agreement
on the new feature matrices across engines and rounds.

```sh
python benchmarks/benchatlas_housing.py "$ATLAS" --select-only
python benchmarks/benchatlas_housing.py "$ATLAS" --baseline "$OLD" \
  --old-revision e7fcd04f --new-revision 5af0bd02 --rounds 6 --repeats 3 \
  --output target/housing-neighborhood.jsonl
python3 benchmarks/benchatlas_report.py docs/research/housing-neighborhood.jsonl \
  --csv target/housing.csv
```

The JSONL header records validation scores and index hashes. Each
trial's `order` is its zero-based position among all six workers.
The recorded `shape` describes the shared 13-column inputs; `width`
describes the actual training design.
