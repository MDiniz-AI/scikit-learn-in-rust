# What if only the axes turn?

## Decision rule for the repeat

Retain the [original decision rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
for each real task. Compare oblique with axis-aligned splits. Require:

1. A mean improvement of at least **.01** in balanced accuracy for
   Wisconsin diagnostic classification or average precision for detecting
   unseen nines. Weight both orientations and each seed equally.
2. A positive mean difference separately before and after rotation.
3. At least **half** the axis prediction throughput. Use the ratio of
   the two median throughputs across seeds and views, as in the original
   study. Also report the median paired ratio: the two summaries can fall
   on opposite sides of .5.

Require all three in **both** the original seed panel (42–49) and the
next panel (50–57), using the corrected streams. Report both panels
regardless of outcome. The two synthetic tasks illustrate mechanisms;
they cannot pass a real-data gate. Both real datasets recur across seeds.
This checks sensitivity on those datasets, not generalization to new ones.

### What changes in the repeat?

* Freeze data generation, splitting, rotation and the 16-tree, depth-eight,
  256-row budget. Keep up to four candidate projections per classification
  node and one per isolation node. The original seed vector `[seed, 0, 0]`
  starts the same PCG64 stream as `seed`. Separate sampling from data
  generation and fix the samples, directions and cut fractions by tree
  and node position before traversing either orientation.
* Fit both families on the same rows. Use ten paired prediction calls per
  case, five in each order, after warm-up. Time array traversal and scoring
  separately from quality metrics. For the axis implementation gather
  only the chosen column. Include node counts: a constant feature can end
  an isolation branch early.
* Hold directions fixed in the displayed coordinates for the primary
  comparison. For a separate control, rotate the normals of an already
  fitted forest with the points. If points and normals move together,
  their dot products are unchanged in exact arithmetic. Compare routing
  before averaging the predictions.
