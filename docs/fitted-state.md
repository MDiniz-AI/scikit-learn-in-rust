# Can two identical lines learn different things?

Fit a line with `Ridge(alpha=1)` to each of these tiny datasets. Both
lines predict **4** at `x = 4`. Save each fit and give both the same
third point, `(3, 0)`. What will they predict now?

| First two points | Feature scatter | Cross product | Old slope | New slope | New prediction at 4 |
|---|---:|---:|---:|---:|---:|
| `(−1, −1.5)`, `(1, 1.5)` | 2 | 3 | 3/3 | 3/9 | 1 |
| `(−2, −2.25)`, `(2, 2.25)` | 8 | 9 | 9/9 | 9/15 | 1.8 |

The slope is the centered cross product divided by the feature scatter
plus the penalty. At first both means are zero. Adding `(3, 0)` moves
the feature mean to 1 and leaves the target mean at zero. Each feature
scatter grows by `2/3 × (3 − 0)² = 6`, while both cross products stay
put. The new prediction at 4 is the new slope times `4 − 1`.
The first line moves further because its original points were closer
together. The old slope and intercept alone can't tell us that.

Try the [Rust check](../tests/linear_state.rs) with
`cargo test --locked --features serde --test linear_state`.
The [Lean proof](../proofs/Streaming.lean) `ridge_resume_gap` compares
the updated slopes by cross multiplication in exact arithmetic.

## Resume a fitted Python model

```python
import pickle
from sklearn_rust import Ridge

for span, target in [(1, 1.5), (2, 2.25)]:
    line = Ridge(alpha=1).partial_fit([[-span], [span]], [-target, target])
    saved = pickle.dumps(line)
    resumed = pickle.loads(saved)
    resumed.partial_fit([[3]], [0])
    print(round(line.predict([[4]])[0], 2), round(resumed.predict([[4]])[0], 2))
# 4.0 1.0
# 4.0 1.8
```

Start with `partial_fit` to retain Ridge's running statistics. With
`p` features these include a `p × p` matrix, even if the next batch has
only one row. A weighted, sparse or multioutput Ridge fit can be saved
for prediction but cannot use that incremental update.

The [round-trip tests](../tests/test_fitted_state.py) cover `pickle`,
`copy.deepcopy` and `joblib` with the same package version:

- `Ridge`, `StandardScaler` and `GaussianNB` can resume a stream. Class
  labels declared before their first observation survive the restart.
- `SGDRegressor`, `SGDClassifier`, `Perceptron` and `SGDOneClassSVM`
  retain their learning clocks. If averaging is paused, the next call can
  [resume the average](../tests/test_fitted_state.py) after loading.
- `MiniBatchKMeans` keeps effective center weights and the random
  generator used to replace low-count centers. `KMeans` and
  `BisectingKMeans` keep predictions and distances.
- `LinearRegression`, `Lasso`, `ElasticNet`, `RidgeClassifier` and
  `LogisticRegression` keep their fitted predictions. Binary decisions
  need one margin; multiclass decisions need one per class.
- A pipeline or search can be saved when **every** component supports it.
  A frozen step shared within a search stays shared within the copy.

To compare two possible next batches in memory, use `copy.deepcopy(line)`
and call `partial_fit` on each branch. The copy gets its own statistics
without encoding a byte stream. [Measure the difference](../BENCHMARKS.md#does-copying-a-fitted-model-need-a-file-format)
on a narrow and a wide table.

Python keeps the parameters and labels. Rust saves the fitted values in
a versioned binary record and checks their dimensions on load. These
records are separate from the [native workflow file](native-workflow.md).
See [#161](https://github.com/dmoliveira/scikit-learn-in-rust/issues/161)
for model families still missing fitted-state support.

## Why save the intermediate centers?

Fit `BisectingKMeans` to `0, 0, 4, 4, 20, 20`. Suppose the first
split gives centers **2** and **20**. The left group splits again,
leaving three centers: **0**, **4** and **20**.

Now try **11.5**. Which center gets it?

- `predict` starts at the original split. The midpoint of 2 and 20 is
  11, so the point goes to the group at 20.
- `transform` gives distances to all three final centers. The nearest
  is 4, at distance 7.5. The group at 20 is 8.5 away.

Saving only the three final centers would silently change predictions
between 11 and 12. The [Lean proof](../proofs/Streaming.lean)
`bisect_route_gap` covers the open interval between the two midpoints.
Double the coordinates to use integers: `left=4`, `leaf=8`, `right=40`,
`q=23`. The [native checks](../tests/online_state.rs) also try a cycle,
two parents sharing a child and a leaf that disagrees with its center.
Run them with `cargo test --locked --features serde --test online_state`.
