# Is an unrated movie a zero?

## Decision rule

Keep the [original stopping rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md):
continue model development only if observed-entry NMF beats **both**
zero filling and the two-bias baseline on held-out rating RMSE in at
least **four of five** MovieLens fits. A reproducible missingness
counterexample is worth retaining regardless. The five fits use the same
people and ratings. They test optimization sensitivity, not five cohorts.

The [original experiment](masked-22ab0a9.json) restarted the latent-factor
generator for initialization. In each synthetic matrix, `W` and `H`
started at half their true values plus 0.1 (up to rounding). Across
14,400 entries the maximum discrepancy was `1.11e−16`. This gives the
optimizer information it could not learn from observed entries alone.
The rating data are real and were never generated from these factors.

For the correction, freeze the complete synthetic matrices, test entries,
observation masks, ratings split and iteration budgets. Vary initialization
using a separate child stream, and give the bias baseline its own shuffle.
Compare the old and new starts **only on the same NMF objective**. Keep
the two missingness mechanisms paired within dataset. Report sensitivity
across the twelve generated matrices and across whole users in the real
holdout. The decision rule still uses the five raw paired comparisons.
