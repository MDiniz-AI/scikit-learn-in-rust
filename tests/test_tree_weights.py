"""Tree weights can influence a loss, a draw distribution or the number of draws."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn import ensemble, tree

import sklearn_rust as rust


@pytest.mark.parametrize("name", [
    "DecisionTreeRegressor", "ExtraTreeRegressor",
    "RandomForestRegressor", "ExtraTreesRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
])
@pytest.mark.parametrize("weight", [1, np.float32(2.)])
def test_scalar_matches_vector_and_rejected_refits_preserve_predictions(name, weight):
    x = np.arange(48.)[:, None]
    y = np.sin(x[:, 0] / 3)
    if name.endswith("Classifier"):
        y = np.where(y < .3, "low", "high")
    opts = dict(random_state=12, max_depth=3)
    reference = tree if name in ("DecisionTreeRegressor", "ExtraTreeRegressor") else ensemble
    if reference is ensemble:
        opts.update(n_estimators=11)
    if name in ("RandomForestRegressor", "ExtraTreesRegressor"):
        opts.update(bootstrap=True, max_samples=.375)
    q = x[::2] + .2
    # The random number generators differ. Compare each implementation to
    # its own full vector, including the effect on fractional draw counts.
    for module in (reference, rust):
        model = getattr(module, name)(**opts)
        model.fit(x, y, sample_weight=np.full(len(y), weight))
        expected = model.predict(q)
        leaves = model.apply(q)
        model.fit(x, y, sample_weight=weight)
        assert_array_equal(model.predict(q), expected)
        assert_array_equal(model.apply(q), leaves)
    for bad in (0., np.inf, np.nan, [1.] * 47, np.ones((48, 1))):
        with pytest.raises(ValueError):
            model.fit(x, y, sample_weight=bad)
        assert_array_equal(model.predict(q), expected)
        assert_array_equal(model.apply(q), leaves)
