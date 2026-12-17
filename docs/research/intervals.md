# Who gets a 90% interval?

## Decision rule and matched controls

Keep the [original rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
and [40 published splits](intervals-4323571.json). Check both endpoints
of every exchangeable test interval against MAPIE 1.6.0 with absolute
tolerance `1e−10`. Require mean coverage between 88% and 92% across
the 40 simulations before interpreting the drift experiment. This gate
applies only to the marginal coverage of split conformal on exchangeable
data. Show subgroup results either way.

Reuse seeds 42–81, matrices, targets, train/calibration/test boundaries,
high-noise indicator, Ridge fit, shift, rounding conventions and original
methods. Compare the first and last 200 test rows of each simulation.
Score the same observations by coverage, full width and interval score.
Average each metric within simulation and then equally across seeds.

Three additional controls use the same 18th of 19 rounded absolute errors
as the rolling rule. They change one choice at a time:

* **Freeze the most recent 19 calibration errors.** Use them for all 400
  predictions. This starts at the same radius as rolling. Keep the
  historical first-19 baseline too.
* **Wait six issues for an answer** instead of one. All calibration labels
  are initially available. Answer `j` may enter the window at issue `j+6`,
  before that prediction. Keep the predictions, errors and order fixed.
* **Permute the last 200 issues together with their labels and groups.**
  Use PCG64 child `(1,)` of each seed for one permutation shared across
  the two arms. Keep one-issue feedback. Fixed-width metrics over those
  200 rows must stay the same. The change for rolling measures sensitivity
  to ordering within that period, not the effect of removing the shift.

Use 2,000 paired whole-simulation bootstrap draws (PCG64 seed 42, child
`(2,)`) to describe uncertainty in the change in late coverage, width and
score. Compare rolling with split on both arms, and each new control
with rolling after the shift. Use linearly interpolated 2.5th and 97.5th
percentiles. Keep the observational stream replay separate.
