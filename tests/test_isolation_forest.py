"""An isolation tree must remember its missing route, not draw again at prediction."""
import pickle
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.ensemble import IsolationForest as Reference
from sklearn.exceptions import NotFittedError

from sklearn_rust import IsolationForest


@pytest.mark.parametrize("exception,expected", [(1., [1, -1, 1]), (np.nan, [1, -1, -1])])
def test_a_new_missing_value_and_a_missing_training_row_take_different_routes(exception, expected):
    # For seed 0 the sample has one exceptional row and three copies of
    # the common reading. A future NaN follows the larger child only when
    # no missing value appeared in the sample.
    x = [[exception], [0.], [0.], [0.]]
    q = [[0.], [1.], [np.nan]]
    model = IsolationForest(n_estimators=1, random_state=0).fit(x)
    assert_array_equal(model.predict(q), expected)
    assert model.predict(q).dtype == np.intp
    c4 = 2 * (np.log(3) + np.euler_gamma) - 1.5
    c3 = 2 * (np.log(2) + np.euler_gamma) - 4 / 3
    paths = np.where(np.array(expected) < 0, 1., 1. + c3)
    assert_allclose(model.score_samples(q), -2. ** (-paths / c4), rtol=1e-14)


def test_unsplittable_missing_values_and_singletons_match_reference():
    q = [[np.nan], [4.]]
    for x in ([[np.nan]] * 4, [[np.nan]], [[0.]]):
        settings = dict(n_estimators=1, random_state=2)
        model = IsolationForest(**settings).fit(x)
        ref = Reference(**settings).fit(x)
        assert model.max_samples_ == ref.max_samples_ == len(x)
        assert model.offset_ == ref.offset_ == -.5
        assert_array_equal(model.score_samples(q), ref.score_samples(q))
        assert_array_equal(model.predict(q), [1, 1])


def test_isolation_reloads_missing_routes_and_contamination_threshold(restore):
    rng = np.random.default_rng(162)
    x = rng.normal(size=(123, 6))[:, ::-1]
    x[::4, :3] = np.nan
    x[:, -1] = np.nan
    q = rng.normal(size=(43, 6))
    q[::5] = np.nan
    q[-1] = 10.
    model = IsolationForest(n_estimators=23, max_samples=53, contamination=.2, random_state=17)
    labels = model.fit_predict(x)
    assert_array_equal(labels, model.predict(x))
    assert_allclose(model.offset_, np.percentile(model.score_samples(x), 20), rtol=1e-14)
    before = model.score_samples(q)
    model.set_params(max_samples=1, contamination="auto")
    saved = restore(model)
    assert saved._model is not model._model
    assert saved.offset_ == model.offset_
    assert saved.max_samples_ == 53
    assert_array_equal(saved.score_samples(q), before)
    assert_array_equal(saved.decision_function(q), before - model.offset_)
    assert_array_equal(saved.predict(q), np.where(before < model.offset_, -1, 1))
    saved.fit(x)
    assert_array_equal(saved.score_samples(q), -.5)
    assert_array_equal(model.score_samples(q), before)
    assert np.ptp(before) > 0.


def test_invalid_data_do_not_replace_a_fitted_isolation_forest():
    model = IsolationForest(n_estimators=1, random_state=0)
    with pytest.raises(NotFittedError):
        model.predict([[0.]])
    model.fit([[np.nan], [0.], [0.], [0.]])
    for bad in ([[np.inf]], [[-np.inf]], [[1j]], np.ones((0, 1)), np.ones((1, 0)), [1.]):
        for operation in (model.fit, model.predict, model.decision_function, model.score_samples):
            with pytest.raises(ValueError):
                operation(bad)
    with pytest.raises(ValueError, match="features"):
        model.score_samples([[0., 1.]])
    for c in (np.nan, 0., .51):
        with pytest.raises(ValueError, match="contamination"):
            model.set_params(contamination=c).fit([[0., 1.]])
    assert_array_equal(model.predict([[np.nan], [0.]]), [-1, 1])


def test_isolation_rejects_invalid_version_and_nonfinite_split_before_scoring():
    model = IsolationForest(n_estimators=1, random_state=0).fit([[np.nan], [0.], [0.], [0.]])
    restore, (version, cls, data) = model._model.__reduce__()
    assert version == 1
    with pytest.raises(ValueError, match="version"):
        restore(2, cls, data)
    # CBOR encodes this zero threshold as a half. Substitute +infinity
    # without changing the length or the rest of the valid tree.
    field = b"threshold\xf9\x00\x00"
    assert data.count(field) == 1
    with pytest.raises(ValueError, match="invalid fitted model"):
        restore(1, cls, data.replace(field, b"threshold\xf9\x7c\x00"))


def test_isolation_fresh_process_and_upstream_checks(tmp_path):
    # Keep estimator_checks' experimental imports out of the catalog tests.
    model = IsolationForest(n_estimators=1, random_state=0).fit([[np.nan], [0.], [0.], [0.]])
    path = tmp_path / "isolation.pkl"
    path.write_bytes(pickle.dumps(model))
    subprocess.run([sys.executable, __file__, str(path)], check=True, timeout=60)


if __name__ == "__main__":
    from sklearn.utils.estimator_checks import (
        check_estimators_pickle, check_outliers_fit_predict, check_outliers_train,
    )

    with open(sys.argv[1], "rb") as stream:
        loaded = pickle.load(stream)
    assert_array_equal(loaded.predict([[np.nan], [0.]]), [-1, 1])
    for check in (check_estimators_pickle, check_outliers_fit_predict, check_outliers_train):
        check("IsolationForest", IsolationForest(n_estimators=17))
