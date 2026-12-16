"""Check fitted predictions, independent copies and the next update after reload."""
import copy
import io
import os
import pickle

import joblib
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_matrix

import sklearn_rust as rust


X = np.random.default_rng(161).normal(size=(73, 5))
Y = 1.7 * X[:, 0] - X[:, 3] + 0.2
QUERY = np.random.default_rng(162).normal(size=(11, 5))


def _joblib(model):
    stream = io.BytesIO()
    joblib.dump(model, stream)
    stream.seek(0)
    return joblib.load(stream)


def _pickle(model):
    return pickle.loads(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


@pytest.fixture(params=[copy.deepcopy, _pickle, _joblib], ids=["deepcopy", "pickle", "joblib"])
def restore(request):
    return request.param


def test_ridge_resumes_from_the_old_statistics_without_mutating_the_original(restore):
    original = rust.Ridge(alpha=.03).partial_fit(X[:49], Y[:49])
    before = original.predict(QUERY)
    restored = restore(original)
    assert_array_equal(restored.predict(QUERY), before)
    restored.set_params(alpha=2.).partial_fit(X[49:], Y[49:])
    control = rust.Ridge(alpha=2.).partial_fit(X[:49], Y[:49]).partial_fit(X[49:], Y[49:])
    assert_array_equal(restored.predict(QUERY), control.predict(QUERY))
    assert_array_equal(original.predict(QUERY), before)
    original.set_params(alpha=2.).partial_fit(X[49:], Y[49:])
    assert_array_equal(original.predict(QUERY), control.predict(QUERY))


def test_saved_aliases_follow_the_copy_even_when_the_native_value_comes_first(restore):
    line = rust.Ridge().partial_fit(X[:49], Y[:49])
    stats, resumed, predictor = restore((line._stats, line, line._model))
    assert stats is resumed._stats and stats is not line._stats
    assert predictor is resumed._model and predictor is not line._model
    resumed.partial_fit(X[49:], Y[49:])
    coef, intercept = stats.solve(1.).parameters()
    assert_array_equal(coef, resumed.coef_)
    assert intercept == resumed.intercept_
    assert_array_equal(predictor.parameters()[0], line.coef_)


def test_scaler_keeps_moments_including_a_previously_constant_column(restore):
    first = X[:49].copy()
    first[:, 1] = 3.
    original = rust.StandardScaler().fit(first)
    restored = restore(original)
    assert_array_equal(restored.transform(QUERY), original.transform(QUERY))
    restored.partial_fit(X[49:])
    control = rust.StandardScaler().fit(first).partial_fit(X[49:])
    assert_array_equal(restored.var_, control.var_)
    assert_array_equal(restored.inverse_transform(QUERY), control.inverse_transform(QUERY))
    assert original.n_samples_seen_ == 49 and original.var_[1] == 0.


def test_gaussian_keeps_the_declared_but_unseen_class(restore):
    classes = np.array(["cyan", "amber", "blue"])
    labels = classes[np.arange(len(Y)) % 3]
    first = labels != "blue"
    original = rust.GaussianNB().partial_fit(X[first], labels[first], classes=classes)
    restored = restore(original)
    before = original.predict_proba(QUERY)
    assert_array_equal(restored.predict_proba(QUERY), before)
    assert_array_equal(restored.classes_, ["amber", "blue", "cyan"])
    restored.partial_fit(X[~first], labels[~first])
    assert_array_equal(original.predict_proba(QUERY), before)
    original.partial_fit(X[~first], labels[~first])
    assert_array_equal(restored.predict_proba(QUERY), original.predict_proba(QUERY))


@pytest.mark.parametrize("estimator, targets", [
    (rust.LinearRegression, Y),
    (rust.LinearRegression, Y[:, None]),
    (rust.Ridge, np.c_[Y, -Y]),
    (rust.Lasso, Y),
    (rust.ElasticNet, Y),
])
def test_sparse_linear_predictions_keep_response_shape(restore, estimator, targets):
    model = estimator().fit(csr_matrix(X), targets)
    restored = restore(model)
    assert_array_equal(restored.coef_, model.coef_)
    assert_array_equal(restored.predict(QUERY), model.predict(QUERY))
    sparse = csr_matrix(QUERY)
    assert_array_equal(restored.predict(sparse), model.predict(sparse))


@pytest.mark.parametrize("estimator", [rust.LogisticRegression, rust.RidgeClassifier])
@pytest.mark.parametrize("cuts", [[0.], [-.5, .5]])
def test_decision_columns_keep_their_class_order(restore, estimator, cuts):
    labels = np.array(["red", "blue", "green"])[np.digitize(Y, cuts)]
    model = estimator().fit(X, labels)
    restored = restore(model)
    assert_array_equal(restored.classes_, model.classes_)
    assert_array_equal(restored.decision_function(QUERY), model.decision_function(QUERY))
    assert_array_equal(restored.predict(csr_matrix(QUERY)), model.predict(csr_matrix(QUERY)))
    if hasattr(model, "predict_proba"):
        assert_array_equal(restored.predict_proba(QUERY), model.predict_proba(QUERY))


def test_grid_with_frozen_preprocessing_keeps_the_trained_winner(restore):
    scaler = rust.StandardScaler().fit(X + 1.)
    pipeline = rust.Pipeline([("scale", rust.FrozenEstimator(scaler)), ("line", rust.Ridge())])
    model = rust.GridSearchCV(pipeline, {"line__alpha": [.1, 1.]}, cv=3).fit(X, Y)
    restored = restore(model)
    assert_array_equal(restored.predict(QUERY), model.predict(QUERY))
    assert_array_equal(restored.cv_results_["split1_test_score"], model.cv_results_["split1_test_score"])
    assert restored.best_params_ == model.best_params_
    frozen = restored.best_estimator_.named_steps["scale"]
    assert frozen.estimator is restored.estimator.named_steps["scale"].estimator
    assert frozen.estimator is not scaler
    assert_array_equal(frozen.transform(QUERY), scaler.transform(QUERY))


@pytest.mark.parametrize("refit", [True, False])
def test_logistic_cv_preserves_evaluated_or_refitted_predictions(refit):
    model = rust.LogisticRegressionCV(alphas=[.1, 1.], cv=3, scoring="neg_log_loss", refit=refit)
    model.fit(X, Y > 0.)
    restored = _pickle(model)
    assert_array_equal(restored.predict_proba(QUERY), model.predict_proba(QUERY))
    assert_array_equal(restored.scores_, model.scores_)
    assert restored.score(X, Y > 0.) == model.score(X, Y > 0.)


def test_malformed_native_state_cannot_replace_a_fitted_model():
    model = rust.Ridge().fit(X, Y)
    before = model.predict(QUERY)
    rebuild, (version, cls, data) = model._stats.__reduce__()
    with pytest.raises(ValueError, match="version"):
        rebuild(version + 1, cls, data)
    for invalid in [b"", data[:-1], data + b"trailing"]:
        with pytest.raises(ValueError):
            rebuild(version, cls, invalid)
    for invalid in [type(model._model), str]:
        with pytest.raises(ValueError):
            rebuild(version, invalid, data)
    assert_array_equal(model.predict(QUERY), before)


def test_process_workers_can_send_fitted_models_back_to_the_caller():
    def train(alpha):
        return os.getpid(), rust.Ridge(alpha=alpha).fit(X[:49], Y[:49])

    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        fitted = joblib.Parallel(n_jobs=2)(joblib.delayed(train)(a) for a in [.1, 10.])
    for (worker, model), alpha in zip(fitted, [.1, 10.]):
        assert worker != os.getpid()
        control = rust.Ridge(alpha=alpha).fit(X[:49], Y[:49])
        assert_array_equal(model.predict(QUERY), control.predict(QUERY))
        model.partial_fit(X[49:], Y[49:])
        control.partial_fit(X[49:], Y[49:])
        assert_array_equal(model.predict(QUERY), control.predict(QUERY))
