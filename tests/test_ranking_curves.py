"""Threshold decisions, endpoints and pruning for binary classification."""
import numpy as np
import pytest
from sklearn import metrics
from sklearn.exceptions import UndefinedMetricWarning

from sklearn_rust import metrics as rust


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_curves_keep_ties_and_prune_only_redundant_points(dtype, weighted):
    scores = np.array([0., -0., .4, .5, .9, .5, .1, .2, .8, .6, .55], dtype=dtype)[::-1]
    labels = np.array(["alert", "normal"])[[0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0]][::-1]
    weights = np.array([3., .1, .7, 1., 0., .4, 1., 1., .3, 0., 0.])[::-1] if weighted else None
    for positive in ["alert", "normal"]:
        opts = dict(pos_label=positive, sample_weight=weights)
        def compare(name, **kw):
            expected = getattr(metrics, name)(labels, scores, **opts, **kw)
            got = getattr(rust, name)(labels[:, None], scores[:, None], **opts, **kw)
            for actual, ref in zip(got, expected, strict=True):
                np.testing.assert_array_equal(actual, ref, strict=True)

        compare("confusion_matrix_at_thresholds")
        for name in ("roc_curve", "precision_recall_curve", "det_curve"):
            for drop in (False, True):
                compare(name, drop_intermediate=drop)


def test_only_complete_tie_groups_contribute_to_precision_and_roc_area():
    y = [-1, 1, -1, 1, 1]
    scores = [.3, .8, .4, .4, 10.]
    w = [1., 1., 2., 1., 0.]
    precision, recall, cuts = rust.precision_recall_curve(y, scores, sample_weight=w)
    np.testing.assert_array_equal(cuts, [.3, .4, .8])
    np.testing.assert_array_equal(precision, [.4, .5, 1., 1.])
    np.testing.assert_array_equal(recall, [1., 1., .5, 0.])
    assert -np.diff(recall) @ precision[:-1] == rust.average_precision_score(y, scores, sample_weight=w)
    fpr, tpr, thresholds = rust.roc_curve(y, scores, sample_weight=w, drop_intermediate=False)
    np.testing.assert_array_equal(thresholds, [np.inf, .8, .4, .3])
    area = np.diff(fpr) @ (tpr[1:] + tpr[:-1]) / 2
    assert area == pytest.approx(rust.roc_auc_score(y, scores, sample_weight=w))
    assert rust.auc(fpr, tpr) == pytest.approx(area)
    assert rust.auc(recall, precision) == .875
    assert rust.average_precision_score(y, scores, sample_weight=w) == .75


@pytest.mark.parametrize("step", [1, -1])
def test_curve_area_preserves_vertical_steps_and_signed_heights(step):
    x = np.array([0, .25, .25, 1.])[::step, None]
    y = np.array([0, 2, -4, -2])[::step]
    assert rust.auc(x, y) == metrics.auc(x, y) == -2.
    assert rust.auc([3, 3], [1., -1.]) == 0.
    assert np.isnan(rust.auc([0, 1], [np.nan, np.nan]))


def test_area_uses_original_integer_widths_and_does_not_overflow_high_endpoints():
    descending = np.array([2**63 + 4, 2**63 + 1, 2**63], dtype=np.uint64)
    assert rust.auc(descending, [1, 3, 5]) == 10.
    assert rust.auc([-2**63, 2**63 - 1], [1., 1.]) == 2.**64
    assert rust.auc([0., 1.], [1e308, 1e308]) == 1e308
    with pytest.raises(ValueError, match="neither increasing nor decreasing"):
        rust.auc(descending[[2, 0, 1]], [0., 1., 1.])


@pytest.mark.parametrize("step", [1, -1])
def test_area_keeps_signed_integer_cancellation_and_extreme_float_scales(step):
    tiny = float.fromhex("0x1p-1074")
    high = 2**62
    for x, y, expected in [
        ([0, 1], [high, 1 - high], .5),
        ([2**63, 2**63 + 3], [high, -high - 1], -1.5),
        ([0, 1], [tiny, tiny], tiny),
        ([0, 2], [tiny, 0.], tiny),
        ([-2.**1023, 2.**1023], [2.**-1023, 2.**-1023], 2.),
        ([-2**1023, 2**1023], [2.**-1023, 2.**-1023], 2.),
    ]:
        assert rust.auc(x[::step], y[::step]) == expected
    with pytest.raises(ValueError, match="neither increasing nor decreasing"):
        rust.auc([-1e308, 1e308, 0.], [1., 1., 1.])


@pytest.mark.parametrize("x,y", [
    ([], []), ([1], [1]), ([0, 1], [1]), ([[0, 1]], [[1, 2]]),
    ([0, 1, 0], [1, 2, 3]), ([1, 2], [0, 1j]),
])
def test_area_requires_two_ordered_vectors(x, y):
    with pytest.raises(ValueError):
        rust.auc(x, y)


def test_one_vs_rest_and_wide_integer_cutoffs_do_not_merge_neighbors():
    high = 2**63 + 1
    y = np.array([high, 4, 7, high], dtype=np.uint64)
    scores = np.array([high, high - 1, 4, 4], dtype=np.uint64)
    tn, fp, fn, tp, cuts = rust.confusion_matrix_at_thresholds(y, scores, pos_label=high)
    np.testing.assert_array_equal(cuts, scores[:3], strict=True)
    thresholds = rust.precision_recall_curve(y, scores, pos_label=high)[2]
    np.testing.assert_array_equal(thresholds, cuts[::-1], strict=True)
    for i, threshold in enumerate(cuts):
        selected = scores >= threshold
        truth = y == high
        assert (tn[i], fp[i], fn[i], tp[i]) == tuple(
            np.count_nonzero(a & b) for a in (~truth, truth) for b in (~selected, selected)
        )
    with pytest.raises(ValueError, match="pos_label"):
        rust.roc_curve(y, scores)


def test_absent_classes_have_distinct_curve_policies():
    with pytest.warns(UserWarning, match="No positive"):
        precision, recall, cuts = rust.precision_recall_curve([0, 1], [1., 2.], sample_weight=[1., 0.])
    np.testing.assert_array_equal(precision, [0., 1.])
    np.testing.assert_array_equal(recall, [1., 0.])
    np.testing.assert_array_equal(cuts, [1.])
    with pytest.warns(UndefinedMetricWarning, match="No negative"):
        fpr, tpr, thresholds = rust.roc_curve([1, 1], [.2, .2])
    assert np.isnan(fpr).all()
    np.testing.assert_array_equal(tpr, [0., 1.])
    np.testing.assert_array_equal(thresholds, [np.inf, .2])
    with pytest.raises(ValueError, match="two classes"):
        rust.det_curve([1, 1], [1., 1.])
    # An imperfect ranking needs the all-negative sentinel, a perfect one does not.
    np.testing.assert_array_equal(rust.det_curve([0, 1], [.8, .6])[2], [.6, .8, np.inf])
    np.testing.assert_array_equal(rust.det_curve([0, 1], [.6, .8])[2], [.8])


@pytest.mark.parametrize("kwargs", [
    {"sample_weight": [-1., 1.]}, {"sample_weight": [0., 0.]},
    {"sample_weight": [np.inf, 0.]}, {"sample_weight": [1.]},
    {"pos_label": [1]}, {"drop_intermediate": "yes"},
])
def test_curve_inputs_are_validated_before_filtering(kwargs):
    with pytest.raises(ValueError):
        rust.roc_curve([0, 1], [1., 2.], **kwargs)


def test_zero_weight_does_not_mask_nonfinite_scores():
    with pytest.raises(ValueError):
        rust.roc_curve([0, 1], [np.inf, 2.], sample_weight=[0., 1.])
