"""Exercise the same dense histogram models with and without the full feature."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import ensemble
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["HistGradientBoostingRegressor", "HistGradientBoostingClassifier"])
@pytest.mark.parametrize("source", ["shared", "global", "integer"])
def test_histogram_stream_across_refits(name, source):
    # Subsampling changes which signal is visible. The validation scores
    # also depend on the first draw, even when all features are available.
    rng = np.random.default_rng(468)
    x = rng.normal(size=(512, 7))
    y = x[:, 2] - .4 * x[:, 5] + .1 * x[:, 0]
    method = "predict"
    if name.endswith("Classifier"):
        y = (y > 0).astype(int)
        method = "decision_function"
    saved = np.random.get_state()

    def fits(module):
        np.random.seed(42)
        stream = np.random.RandomState(42) if source == "shared" else np.random
        param = {"shared": stream, "global": None, "integer": 42}[source]
        model = getattr(module, name)(random_state=param, max_iter=3, max_leaf_nodes=2,
                                      early_stopping=True, validation_fraction=.25)
        answers = []
        for fraction in (.5, .5, 1.):
            model.set_params(max_features=fraction).fit(x, y)
            answers.append((model.validation_score_, getattr(model, method)(x)))
        return answers, stream.randint(2**32, size=4)

    try:
        actual, after = fits(rust)
        expected, next_values = fits(ensemble)
        assert_array_equal(after, next_values)
        for (loss, response), (ref_loss, ref_response) in zip(actual, expected, strict=True):
            assert_allclose(loss, ref_loss, rtol=2e-7, atol=1e-9)
            assert_allclose(response, ref_response, rtol=2e-7, atol=1e-7)
    finally:
        np.random.set_state(saved)


def test_histogram_clone_owns_its_stream_and_bad_rows_do_not_advance_it():
    stream = np.random.RandomState(42)
    model = rust.HistGradientBoostingRegressor(random_state=stream, max_features=.5,
                                               min_samples_leaf=1, max_iter=1)
    independent = clone(model)
    x = np.zeros((4, 7))
    x[:, 2] = y = [-1., -1., 1., 1.]
    with pytest.raises(ValueError):
        model.fit(x, y[:-1])
    assert_array_equal(model.fit(x, y).predict(x), independent.fit(x, y).predict(x))
    assert stream is model.random_state and stream is not independent.random_state
    assert stream.randint(2**32) == independent.random_state.randint(2**32) == 4083286876


@pytest.mark.parametrize("name", ["HistGradientBoostingRegressor", "HistGradientBoostingClassifier"])
def test_histogram_checks_targets_weights_and_options_before_drawing(name):
    x = np.arange(4.)[:, None]
    y = [0, 0, 1, 1]
    for module in (ensemble, rust):
        stream = np.random.RandomState(42)
        model = getattr(module, name)(random_state=stream)
        for target, weights in [(y, [1.]), (y, [1., np.nan, 1., 1.]), ([0, 0, 1, np.nan], None)]:
            with pytest.raises(ValueError):
                model.fit(x, target, sample_weight=weights)
        with pytest.raises(ValueError):
            model.set_params(max_features=0.).fit(x, y)
        assert stream.randint(2**32) == 1608637542


@pytest.mark.parametrize("kind", ["regression", "binary", "masked", "multiclass"])
def test_histogram_holdout_and_each_stage(kind):
    rng = np.random.default_rng(196)
    x = rng.integers(0, 8, (10005, 4)).astype(float)[:, ::2]
    x[::13, 0] = np.nan
    q = rng.uniform(-1., 9., (257, 2))
    q[::11, 0] = np.nan
    high = x[:, 0] >= 4
    w = rng.uniform(.1, 2., len(x))[::-1]
    if kind == "regression":
        name = "HistGradientBoostingRegressor"
        y = high * 3. + rng.normal(0., .1, len(x))
    else:
        name = "HistGradientBoostingClassifier"
        y = np.where(high ^ (rng.random(len(x)) < .12), "red", "blue")
        if kind in ("masked", "multiclass"):
            y[::5] = "lime"
        if kind == "masked":
            w[::5] = 0.
    options = dict(max_iter=6, max_leaf_nodes=2, random_state=196, tol=10., n_iter_no_change=3)
    model = getattr(rust, name)(**options).fit(x, y, sample_weight=w)
    ref = getattr(ensemble, name)(**options).fit(x, y, sample_weight=w)
    assert model.do_early_stopping_ and ref.do_early_stopping_
    assert model.is_categorical_ is ref.is_categorical_ is None
    assert model.n_features_in_ == ref.n_features_in_ == 2
    assert model.n_iter_ == ref.n_iter_ == 3
    assert model.n_trees_per_iteration_ == ref.n_trees_per_iteration_
    assert clone(model).get_params() == model.get_params()
    # The reference stores gradients as float32; Rust accumulates float64.
    for field in ("train_score_", "validation_score_"):
        assert_allclose(getattr(model, field), getattr(ref, field), rtol=2e-7, atol=1e-9)
    for actual, expected in zip(model.staged_predict(q), ref.staged_predict(q), strict=True):
        if kind == "regression":
            assert_allclose(actual, expected, atol=1e-7)
        else:
            assert_array_equal(actual, expected)
    assert_array_equal(actual, model.predict(q))
    if kind != "regression":
        assert_array_equal(model.classes_, ref.classes_)
        for method in ("decision_function", "predict_proba"):
            stages = getattr(model, "staged_" + method)(q)
            reference = getattr(ref, "staged_" + method)(q)
            for a, b in zip(stages, reference, strict=True):
                # Relative tolerance alone for the masked class probability.
                assert_allclose(a, b, rtol=2e-7, atol=0. if method == "predict_proba" else 1e-7)
            assert_array_equal(a, getattr(model, method)(q))


@pytest.mark.parametrize("weights", [None, "balanced", {1: 3.}])
def test_class_weights_match_reference_for_contiguous_labels(weights):
    x = np.arange(60.)[:, None]
    y = np.repeat([1, 0], [20, 40])
    w = np.linspace(.5, 2., len(y))
    opts = dict(class_weight=weights, min_samples_leaf=2, max_iter=3, random_state=42)
    model = rust.HistGradientBoostingClassifier(**opts).fit(x, y, w)
    ref = ensemble.HistGradientBoostingClassifier(**opts).fit(x, y, w)
    assert_allclose(model.predict_proba(x), ref.predict_proba(x), rtol=1e-7)
    assert not model.do_early_stopping_
    assert model.train_score_.size == model.validation_score_.size == 0


def test_partial_dictionary_weights_the_named_label_not_its_sorted_position():
    x, y = np.arange(4.)[:, None], [1, 2, 1, 2]
    opts = dict(max_iter=1, random_state=1)
    model = rust.HistGradientBoostingClassifier(class_weight={1: 3.}, **opts).fit(x, y)
    oracle = rust.HistGradientBoostingClassifier(**opts).fit(x, y, [3., 1., 3., 1.])
    query = [[-1.], [5.]]
    # With no possible split, label 1 owns six of the eight weight units.
    assert_array_equal(model.classes_, [1, 2])
    assert_allclose(model.predict_proba(query), [[.75, .25]] * 2)
    assert_array_equal(model.predict_proba(query), oracle.predict_proba(query))
    assert_array_equal(model.predict(query), [1, 1])


@pytest.mark.parametrize("labels,weights", [
    (["small", "large"], {"small": 3.}),
    (["a", "b"], {"a": 1., "b": 2.}),
    ([1, 2], {1: 3.}),
    ([2, -1, 7], {2: .5, 7: 2.}),
])
def test_class_dictionary_multiplies_row_weights_and_rejected_refit_keeps_model(labels, weights):
    x = np.arange(60.)[:, None]
    y = np.repeat(labels, len(x) // len(labels))
    w = np.linspace(.5, 2., len(y))
    combined = w * [weights.get(label, 1.) for label in y]
    opts = dict(min_samples_leaf=2, max_iter=3, random_state=42)
    model = rust.HistGradientBoostingClassifier(class_weight=weights, **opts).fit(x, y, w)
    oracle = rust.HistGradientBoostingClassifier(**opts).fit(x, y, combined)
    ref = ensemble.HistGradientBoostingClassifier(**opts).fit(x, y, combined)
    q = x[::3] + .25
    assert_array_equal(model.predict_proba(q), oracle.predict_proba(q))
    assert_allclose(model.predict_proba(q), ref.predict_proba(q), rtol=2e-7)
    assert_array_equal(model.predict(q), ref.predict(q))
    with pytest.raises(ValueError, match="class_weight"):
        model.set_params(class_weight={0: 3.}).fit(x, y)
    assert_array_equal(model.classes_, oracle.classes_)
    assert_array_equal(model.predict_proba(q), oracle.predict_proba(q))
    assert_array_equal(model.predict(q), oracle.predict(q))


def test_zero_weight_changes_leaf_eligibility_but_not_its_mean():
    x = [[0.], [0.], [1.], [2.]]
    y = [0., 0., 9., -1e9]
    model = rust.HistGradientBoostingRegressor(max_iter=1, learning_rate=1., min_samples_leaf=2)
    with pytest.raises(NotFittedError):
        model.predict(x)
    model.fit(x, y, [1., 1., 1., 0.])
    q = [[.5], [.51], [1.25], [np.nan]]
    assert_array_equal(model.predict(q), [0., 9., 9., 9.])
    for bad in ([0.] * 4, [1.], [[1.]] * 4, [1., 1., np.nan, 0.]):
        with pytest.raises(ValueError):
            model.fit(x, y, bad)
        assert_array_equal(model.predict(q), [0., 9., 9., 9.])


def test_iterators_keep_the_original_trees_and_label_space_across_refits():
    x = np.arange(12.)[:, None]
    y = np.repeat(["A", "B"], 6)
    model = rust.HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=1).fit(x, y)
    seq = model.staged_predict_proba(x)
    labels = model.staged_predict(x)
    first = next(seq)
    first.fill(-1.)
    expected = model.predict_proba(x)
    model.fit(x, np.full(12, 71), sample_weight=1)
    assert_array_equal(list(seq)[-1], expected)
    assert_array_equal(list(labels)[-1], y)
    assert_array_equal(model.classes_, [71])
    assert_array_equal(model.predict(x), np.full(12, 71))
    assert_array_equal(list(model.staged_predict(x))[-1], model.predict(x))
    assert_allclose(model.predict_proba(x)[:, 1], 10 * np.finfo(float).eps, rtol=1e-12)
    with pytest.raises(ValueError):
        model.fit(x, y, np.zeros(12))
    assert_array_equal(model.classes_, [71])


@pytest.mark.parametrize("name", ["HistGradientBoostingRegressor", "HistGradientBoostingClassifier"])
def test_infinite_values_are_observed_not_missing(name):
    x = np.array([[-np.inf], [0.], [np.inf], [np.nan]])
    y = [0, 2, 4, 6] if name.endswith("Regressor") else [0, 0, 1, 1]
    q = np.array([[-np.inf], [-1e308], [1e300], [np.nextafter(1e300, np.inf)], [np.inf], [np.nan]])
    opts = dict(max_iter=1, learning_rate=1., min_samples_leaf=1)
    fit = getattr(rust, name)(**opts).fit(x, y)
    ref = getattr(ensemble, name)(**opts).fit(x, y)
    assert_allclose(fit.predict(q), ref.predict(q), atol=1e-12)
    assert_array_equal(next(fit.staged_predict(q)), fit.predict(q))
    if name.endswith("Classifier"):
        assert_allclose(fit.predict_proba(q), ref.predict_proba(q), rtol=1e-12)


@pytest.mark.parametrize("name", ["HistGradientBoostingRegressor", "HistGradientBoostingClassifier"])
def test_single_column_target_and_invalid_shapes(name):
    x = np.arange(12.)[:, None]
    y = (x > 5).astype(int)
    for module in (ensemble, rust):
        fit = getattr(module, name)(max_iter=1, min_samples_leaf=1).fit(x, y)
        assert fit.predict(x).shape == (len(x),)
        for bad in (y[:-1], np.hstack((y, y))):
            with pytest.raises(ValueError):
                fit.fit(x, bad)
        fit.fit(x, y[:, 0])
        methods = ["predict", "staged_predict"]
        if name.endswith("Classifier"):
            methods += ["predict_proba", "decision_function", "staged_predict_proba", "staged_decision_function"]
        for method in methods:
            for query in (x[:, 0], x[:0], np.hstack((x, x))):
                with pytest.raises(ValueError):
                    list(getattr(fit, method)(query))


def test_scalar_unit_weight_selects_the_weighted_draw_above_the_cap():
    x = np.arange(200_001.)[:, None]
    y = (x[:, 0] > 25_000).astype(float)
    q = np.arange(24_000., 26_000.)[:, None]
    opts = dict(max_bins=8, max_iter=1, max_leaf_nodes=2, early_stopping=False, random_state=196)
    for module in (ensemble, rust):
        cfg = module.HistGradientBoostingRegressor(**opts)
        plain, unit, vector = [
            cfg.fit(x, y, sample_weight=w).predict(q) for w in (None, 1., np.ones(len(y)))
        ]
        assert_array_equal(unit, vector)
        assert not np.array_equal(plain, unit)
        if module is ensemble:
            reference = plain, unit
        else:
            assert_allclose((plain, unit), reference, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("validation", [None, 7, .2])
def test_validation_count_or_fraction_and_no_holdout(validation):
    x = np.arange(41.)[:, None]
    y = np.cos(x[:, 0] * .1)
    opts = dict(early_stopping=True, validation_fraction=validation, random_state=42,
                min_samples_leaf=2, max_leaf_nodes=2, max_iter=3)
    fit = rust.HistGradientBoostingRegressor(**opts).fit(x, y, sample_weight=2.)
    ref = ensemble.HistGradientBoostingRegressor(**opts).fit(x, y, sample_weight=2.)
    assert_allclose(fit.train_score_, ref.train_score_, rtol=1e-7)
    assert_allclose(fit.validation_score_, ref.validation_score_, rtol=1e-7)
    assert_allclose(fit.predict(x), ref.predict(x), atol=1e-7)


@pytest.mark.parametrize("loss, q", [
    ("absolute_error", None), ("quantile", .25), ("quantile", .5), ("quantile", .9),
])
@pytest.mark.parametrize("weighted", [False, True])
def test_histogram_residual_quantiles_and_scores(loss, q, weighted):
    # An explicit vector of ones uses inverse-CDF ranks. Without weights
    # the median of an even group lies between its two middle observations.
    x = np.arange(8.)[:, None]
    y = np.array([0., 1., 2., 4., 6., 8., 10., 1000.])
    w = np.ones(len(y)) if weighted else None
    opts = dict(loss=loss, quantile=q, learning_rate=1., max_iter=1, max_leaf_nodes=2,
                min_samples_leaf=2, early_stopping=True, validation_fraction=None, random_state=42)
    model = rust.HistGradientBoostingRegressor(**opts)
    fit = clone(model).fit(x, y, sample_weight=w)
    ref = ensemble.HistGradientBoostingRegressor(**opts).fit(x, y, sample_weight=w)
    pred = fit.predict(x)
    assert_allclose(pred, ref.predict(x), atol=1e-12)
    assert_allclose(fit.train_score_, ref.train_score_, atol=1e-12)
    residual = y - pred
    costs = abs(residual) if q is None else np.maximum(q * residual, (q - 1) * residual)
    assert_allclose(-fit.train_score_[-1], costs.mean())


@pytest.mark.parametrize("loss, q", [("absolute_error", None), ("quantile", .2), ("quantile", .8)])
def test_histogram_quantile_stages_with_missing_features_and_holdout(loss, q):
    rng = np.random.default_rng(629)
    x = rng.integers(0, 2, size=(401, 1)).astype(float)
    y = x[:, 0] * 12. + rng.normal(size=len(x))
    x[x[:, 0] == 0, 0] = np.nan
    w = rng.integers(0, 7, size=len(x)).astype(float)
    y[w == 0] = 1.e12
    opts = dict(loss=loss, quantile=q, max_iter=8, max_leaf_nodes=2, max_bins=7,
                early_stopping=True, validation_fraction=.2, random_state=19, l2_regularization=3.)
    fit = rust.HistGradientBoostingRegressor(**opts).fit(x, y, sample_weight=w)
    ref = ensemble.HistGradientBoostingRegressor(**opts).fit(x, y, sample_weight=w)
    query = [[np.nan], [-1.], [1.], [np.inf]]
    for got, expected in zip(fit.staged_predict(query), ref.staged_predict(query), strict=True):
        assert_allclose(got, expected, atol=1e-12)
    assert_array_equal(got, fit.predict(query))
    assert_allclose(fit.train_score_, ref.train_score_, atol=1e-12)
    assert_allclose(fit.validation_score_, ref.validation_score_, atol=1e-12)


@pytest.mark.parametrize("q", [None, 0., 1., -.1, np.nan, np.inf, "0.5"])
def test_invalid_histogram_quantile_preserves_reference_draw_order(q):
    # Endpoints and None pass parameter validation. Only the pinball loss
    # rejects them, after the holdout and feature seeds have been drawn.
    def next_draw(module):
        stream = np.random.RandomState(42)
        model = module.HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=stream)
        with pytest.raises((TypeError, ValueError), match="quantile"):
            model.fit([[1.], [2.]], [0., 1.])
        return stream.randint(2**32)

    assert next_draw(rust) == next_draw(ensemble)


@pytest.mark.parametrize("loss, q", [("absolute_error", None), ("quantile", .5)])
def test_histogram_equal_gain_prefers_missing_right_before_a_smaller_cut(loss, q):
    # Either 0 + NaNs or 0 + 1 gives a three-row left child with two
    # overpredictions. Only the latter sends missing values to the right.
    x = np.array([0., 1., 1., 2., np.nan, np.nan])[:, None]
    y = np.array([0., 1., 4., 5., 2., 3.])
    for module in (ensemble, rust):
        fit = module.HistGradientBoostingRegressor(
            loss=loss, quantile=q, learning_rate=1., min_samples_leaf=3, max_iter=1, random_state=42,
        ).fit(x, y)
        assert_array_equal(fit.predict(x), [1., 1., 1., 3., 3., 3.])


def test_histogram_median_missing_fallback_uses_all_training_rows():
    x = np.column_stack((np.repeat([0., 1.], 5), [0., 0., 0., 0., 1., 0., 0., 0., 1., np.nan]))
    y = np.array([0., 1., 2., 3., 9., 5., 6., 7., 4., 8.])
    for seen, expected in [(np.nan, 9.), (0., 1.5)]:
        x[-1, 1] = seen
        for module in (ensemble, rust):
            fit = module.HistGradientBoostingRegressor(
                loss="absolute_error", min_samples_leaf=1, learning_rate=1., max_iter=1, random_state=42,
            ).fit(x, y)
            assert fit.predict([[0., np.nan]])[0] == expected


def test_histogram_quantile_refit_and_loss_monitoring_without_splits():
    x = np.zeros((10, 2))
    y = np.arange(10.)
    model = rust.HistGradientBoostingRegressor(
        "quantile", quantile=.25, early_stopping=True, validation_fraction=None,
        n_iter_no_change=3, random_state=42,
    )
    assert_array_equal(model.fit(x, y).predict(x), np.full(len(x), 2.25))
    assert model.n_iter_ == 3
    assert_allclose(model.train_score_, np.full(4, -0.9375))
    model.set_params(loss="absolute_error", quantile=None)
    assert_array_equal(model.fit(x, y, sample_weight=1.).predict(x), np.full(len(x), 4.))
    assert_allclose(model.train_score_, np.full(4, -2.5))
    model.set_params(loss="squared_error", quantile=1.)
    assert_allclose(model.fit(x, y).predict(x), 4.5)
    assert "quantile" not in rust.HistGradientBoostingClassifier().get_params()


@pytest.mark.parametrize("bad", [
    dict(max_bins=256), dict(max_depth=0), dict(early_stopping="yes"),
    dict(random_state=2**32), dict(loss="poisson"), dict(scoring="r2"),
    dict(max_features=0.), dict(max_features=1), dict(n_iter_no_change=0),
])
def test_invalid_parameters_fail_at_fit(bad):
    with pytest.raises(ValueError):
        rust.HistGradientBoostingRegressor(**bad).fit([[1.], [2.]], [0., 1.])
