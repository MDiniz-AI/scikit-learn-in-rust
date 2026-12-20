"""Binary scores use all ties together, including signed zero."""
import numpy as np
import pytest
from sklearn import metrics
from sklearn.exceptions import UndefinedMetricWarning

from sklearn_rust import metrics as rust


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("labels", [[1, 2], ["event", "other"], [-5, 9]])
def test_positive_class_orientation_at_tied_thresholds(labels, weighted):
    y = np.asarray(labels)[[0, 1, 1, 0, 1, 0, 0]]
    score = np.array([.8, .8, -0., 0., .3, .2, .5])
    w = np.array([1., 2., .5, 1., 0., 3., .75]) if weighted else None
    for label in labels:
        opts = dict(pos_label=label, sample_weight=w)
        expected = metrics.average_precision_score(y, score, **opts)
        assert rust.average_precision_score(y[:, None], score, **opts) == pytest.approx(expected)
    expected = metrics.roc_auc_score(y, score, sample_weight=w)
    assert rust.roc_auc_score(y, score[:, None], sample_weight=w) == pytest.approx(expected)


def test_integer_labels_are_compared_before_any_float_conversion():
    y = [-1, 2**63 + 1, -1, 2**63 + 1]
    assert rust.roc_auc_score(y, [0., 1., 2., 3.]) == .75
    assert rust.average_precision_score(y, [0., 1., 2., 3.], pos_label=2**63 + 1) == pytest.approx(5 / 6)
    with pytest.raises(ValueError, match="pos_label"):
        rust.average_precision_score(y, [0., 1., 2., 3.], pos_label=2**63)


@pytest.mark.parametrize("scores", [
    np.array([2**63, 2**63 + 1, 2**63, 2**63 + 2], dtype=np.uint64),
    np.array([-2**63, -2**63 + 1, -2**63, -2**63 + 2], dtype=np.int64),
    [-1, 2**63, -1, 2**63 + 1],
])
def test_adjacent_integer_scores_are_not_false_ties(scores):
    for name in ("average_precision_score", "roc_auc_score"):
        score = getattr(rust, name)
        assert score([0, 1], scores[:2]) == 1.
        for labels in ([0, 1, 1, 0], [1, 0, 0, 1]):
            w = [1., 2., 3., .5]
            expected = getattr(metrics, name)(labels, [0., 1., 0., 2.], sample_weight=w)
            assert score(labels, scores, sample_weight=w) == pytest.approx(expected)


@pytest.mark.parametrize("name", ["average_precision_score", "roc_auc_score"])
def test_weight_scale_and_permutations_do_not_split_ties(name):
    rng = np.random.default_rng(655)
    y = np.zeros(4109, dtype=int)
    y[[1, 101, 2048, -1]] = 1
    scores = rng.integers(-16, 17, len(y)).astype(float)
    weights = rng.uniform(.1, 1., len(y))
    weights[::11] = 0.
    expected = getattr(metrics, name)(y, scores, sample_weight=weights)
    for scale in [1e-300, 1., 1e300]:
        idx = rng.permutation(len(y))
        got = getattr(rust, name)(y[idx], scores[idx], sample_weight=scale * weights[idx])
        assert got == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("name", ["average_precision_score", "roc_auc_score"])
def test_invalid_scores_labels_and_weights_are_rejected_before_scoring(name):
    score = getattr(rust, name)
    for bad in [[], [1, 2, 3], [0., .1], [1., np.nan], [0, 1j]]:
        with pytest.raises(ValueError):
            score(bad, np.arange(len(bad)))
    for bad in [[1, 0, 2], [0, np.inf], [1., np.nan], [0, 1j], [[0, 1]]]:
        with pytest.raises(ValueError):
            score([0, 1], bad, sample_weight=[1, 0])
    for bad in [[1], [1, np.inf], [1, np.nan], [-1, 2], [0, 0], [1j, 1], [[1, 1]]]:
        with pytest.raises(ValueError):
            score([0, 1], [1, 0], sample_weight=bad)


def test_one_class_and_empty_weighted_class():
    for y, w in [([0, 0], None), ([0, 1], [1, 0])]:
        with pytest.warns(UserWarning, match="No positive class"):
            assert rust.average_precision_score(y, [0., 1.], sample_weight=w) == 0.
        with pytest.warns(UndefinedMetricWarning, match="Only one class|No positive"):
            assert np.isnan(rust.roc_auc_score(y, [0., 1.], sample_weight=w))
    assert rust.average_precision_score([1], [4.]) == 1.
    with pytest.warns(UndefinedMetricWarning, match="Only one class"):
        assert np.isnan(rust.roc_auc_score([1], [4.]))
    with pytest.warns(UndefinedMetricWarning, match="No negative"):
        assert np.isnan(rust.roc_auc_score([1, 0], [4., 5.], sample_weight=[2., 0.]))


@pytest.mark.parametrize("limit", [.01, .25, .5, .75, 1.])
def test_partial_roc_auc_clips_tied_scores_and_uses_the_higher_label(limit):
    y = np.array(["hit", "miss"])[[0, 1, 1, 0, 1, 0, 0]][::-1]
    ranks = np.array([0, 0, 2, 2, 3, 1, 4], dtype=np.uint64)[::-1]
    scores = ranks + np.uint64(2**63)
    weights = np.array([1., 2., .5, 1., 3., .75, 0.])[::-1]
    for w in (None, weights):
        expected = metrics.roc_auc_score(y, ranks, sample_weight=w, max_fpr=limit)
        got = rust.roc_auc_score(y, scores[:, None], sample_weight=w, max_fpr=limit)
        assert got == pytest.approx(expected, abs=1e-15)
        if limit == 1.:
            assert got == rust.roc_auc_score(y, scores, sample_weight=w)


def test_partial_roc_auc_has_defined_chance_and_invalid_input_policies():
    assert rust.roc_auc_score([0, 1], [0., 1.], max_fpr=np.nextafter(0., 1.)) == 1.
    assert rust.roc_auc_score([0, 1], [0., -0.], max_fpr=.1) == .5
    with pytest.warns(UndefinedMetricWarning, match="No positive"):
        assert np.isnan(rust.roc_auc_score([0, 1], [2., 0.], sample_weight=[1., 0.], max_fpr=.2))
    for limit in [0., -1., 1.001, np.nan, np.inf, "0.2"]:
        with pytest.raises(ValueError, match="max_fpr"):
            rust.roc_auc_score([0, 1], [0., 1.], max_fpr=limit)
    with pytest.raises(ValueError):
        rust.roc_auc_score([0, 1, 0], [0., 1., np.nan], sample_weight=[1., 1., 0.], max_fpr=.1)
