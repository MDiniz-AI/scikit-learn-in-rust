"""Pairwise similarities, distances, classification and regression scores."""
import warnings

import numpy as np
from . import _native


def nan_euclidean_distances(X, Y=None):
    """Rescale squared distances by total columns divided by shared columns."""
    from ._base import _array
    return _native.nan_distances(_array(X), None if Y is None else _array(Y))


def pairwise_kernels(X, Y=None, metric="linear", *, gamma=None, degree=3, coef0=1.):
    """Compute a dense Gram matrix for two dense or CSR feature matrices."""
    from ._base import _features, _integer
    opts = (metric, gamma, _integer(degree, "degree", 0), coef0)
    return _native.pairwise(_features(X), None if Y is None else _features(Y), opts)


def _vectors(a, b):
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Expected two nonempty vectors of equal length")
    return a, b


def _classification(metric, y_true, y_pred, pos_label=None):
    from ._base import _label_array, _label_pair, _valid_label_numbers
    a, b = _vectors(_label_array(y_true), _label_array(y_pred))
    if (a.dtype.kind in "US") != (b.dtype.kind in "US"):
        raise ValueError("Incompatible label types")
    if not all(_valid_label_numbers(v, discrete=False) for v in (a, b)):
        raise ValueError("Labels must be finite")
    # Joining int64 and uint64 first can turn distinct labels into a hit.
    labels = np.concatenate(_label_pair(a, b))
    if metric == "f1":
        labels, positive = _label_pair(labels, _label_array(pos_label))
        if positive.ndim:
            raise ValueError("Expected a single positive label")
        codes = (labels == positive).astype(np.uintp)
    else:
        _, codes = np.unique(labels, return_inverse=True)
        codes = codes.astype(np.uintp, copy=False)
    return metric, codes[:len(a)], codes[len(a):]


def accuracy_score(y_true, y_pred, *, sample_weight=None):
    """Correct fraction of the evaluation mass, using nonnegative row weights."""
    args = _classification("accuracy", y_true, y_pred)
    if sample_weight is None:
        return _native.classification_score(*args)
    weights = np.asarray(sample_weight)
    if np.iscomplexobj(weights) or weights.shape != args[1].shape:
        raise ValueError("Expected one real weight per observation")
    return _native.classification_score(*args, weights.astype(np.float64, copy=False))


def balanced_accuracy_score(y_true, y_pred):
    return _native.classification_score(*_classification("balanced_accuracy", y_true, y_pred))


def f1_score(y_true, y_pred, *, pos_label=1):
    """F1 for one label versus all remaining labels."""
    return _native.classification_score(*_classification("f1", y_true, y_pred, pos_label))


def _positive_index(classes, pos_label):
    from ._base import _label_array, _label_pair
    labels, positive = _label_pair(classes, _label_array(pos_label))
    if positive.ndim:
        raise ValueError("Expected a single positive label")
    matches = np.flatnonzero(labels == positive)
    if not len(matches):
        if len(labels) == 1:
            return -1
        raise ValueError(f"pos_label={pos_label!r} is not a valid label: {classes.tolist()!r}")
    return int(matches[0])


def _ranking(metric, y_true, y_score, sample_weight, pos_label=None):
    from ._base import _Classifier, _label_array, _real_array

    def vector(a):
        return a[:, 0] if a.ndim == 2 and a.shape[1] == 1 else a

    y, scores = _vectors(vector(_label_array(y_true)), vector(_real_array(y_score)))
    classes, codes = _Classifier._labels(y)
    if classes.size > 2:
        raise ValueError("Expected binary class labels")
    if metric == "average_precision":
        positive = _positive_index(classes, pos_label)
        if positive != 1:
            codes = (codes == positive).astype(np.uintp)

    weights = None if sample_weight is None else _real_array(sample_weight)
    if weights is not None and weights.shape != codes.shape:
        raise ValueError("Expected one weight per observation")
    active = codes if weights is None else codes[weights != 0]
    if metric == "roc_auc" and active.size and active.min() == active.max():
        # Rust requires two classes with positive mass. Python reports an
        # undefined metric, but invalid inputs must still fail before warning.
        if not np.isfinite(scores).all():
            raise ValueError("ROC AUC requires finite scores")
        if weights is not None and (not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("Expected finite nonnegative weights")
        try:
            from sklearn.exceptions import UndefinedMetricWarning  # type: ignore[import-untyped]
        except ImportError:
            UndefinedMetricWarning = UserWarning
        if classes.size == 1:
            message = "Only one class is present in y_true. ROC AUC score is not defined in that case."
        else:
            message = f"No {'positive' if not active[0] else 'negative'} samples in y_true with positive weight."
        warnings.warn(message, UndefinedMetricWarning, stacklevel=3)
        return float("nan")

    value = _native.ranking_score(metric, codes, scores, weights)
    if metric == "average_precision" and not active.any():
        warnings.warn("No positive class found in y_true, recall is set to one for all thresholds.",
                      UserWarning, stacklevel=3)
    return value


def average_precision_score(y_true, y_score, *, pos_label=1, sample_weight=None):
    """Binary, non-interpolated average precision. Larger scores favor pos_label."""
    return _ranking("average_precision", y_true, y_score, sample_weight, pos_label)


def roc_auc_score(y_true, y_score, *, sample_weight=None):
    """Binary ROC AUC for scores of the larger label, giving half credit for ties."""
    return _ranking("roc_auc", y_true, y_score, sample_weight)


def _regression(metric, y_true, y_pred, sample_weight, multioutput, force_finite=True, quantile=.5):
    from ._base import _array
    def matrix(values):
        values = _array(values)
        if values.ndim not in (1, 2):
            raise ValueError("Expected vector or matrix targets")
        return values[:, None] if values.ndim == 1 else values

    a, b = matrix(y_true), matrix(y_pred)
    w = None if sample_weight is None else _array(sample_weight)
    if w is not None and w.ndim != 1:
        raise ValueError("Expected one weight per observation")
    outputs = None
    if not isinstance(multioutput, str):
        outputs = _array(multioutput)
        if outputs.ndim != 1 or a.shape[1] == 1:
            raise ValueError("Output weights require multiple targets")
        multioutput = "weighted"
    return _native.regression_score(metric, a, b, (multioutput, force_finite, quantile), w, outputs)


def mean_absolute_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("mae", y_true, y_pred, sample_weight, multioutput)


def mean_pinball_loss(y_true, y_pred, *, sample_weight=None, alpha=.5, multioutput="uniform_average"):
    """Mean loss with underestimates weighted by alpha and overestimates by 1 - alpha."""
    return _regression("pinball", y_true, y_pred, sample_weight, multioutput, quantile=alpha)


def mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("mse", y_true, y_pred, sample_weight, multioutput)


def root_mean_squared_error(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average"):
    return _regression("rmse", y_true, y_pred, sample_weight, multioutput)


def mean_absolute_percentage_error(y_true, y_pred, *, sample_weight=None,
                                   multioutput="uniform_average"):
    return _regression("mape", y_true, y_pred, sample_weight, multioutput)


def r2_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average", force_finite=True):
    """Fraction of target scatter explained by the predictions.

    Both inputs are converted to float64 before accumulating squared errors
    and scatter. For 100,000 alternating targets -1 and 1, the scatter is
    100,000, too large for float16 even if every prediction fits exactly.
    Predicting half each target gives R² = 1 - 25,000 / 100,000 = 0.75.
    """
    return _regression("r2", y_true, y_pred, sample_weight, multioutput, force_finite)


def explained_variance_score(y_true, y_pred, *, sample_weight=None, multioutput="uniform_average",
                             force_finite=True):
    return _regression("explained_variance", y_true, y_pred, sample_weight, multioutput, force_finite)


def _tweedie(y_true, y_pred, power, score, sample_weight):
    from ._base import _array
    a, b = _vectors(_array(y_true), _array(y_pred))
    w = None if sample_weight is None else _array(sample_weight)
    if w is not None and w.ndim != 1:
        raise ValueError("Expected one weight per observation")
    return _native.tweedie(a, b, power, score, w)


def mean_tweedie_deviance(y_true, y_pred, *, sample_weight=None, power=0):
    return _tweedie(y_true, y_pred, power, False, sample_weight)


def mean_poisson_deviance(y_true, y_pred, *, sample_weight=None):
    return _tweedie(y_true, y_pred, 1, False, sample_weight)


def mean_gamma_deviance(y_true, y_pred, *, sample_weight=None):
    return _tweedie(y_true, y_pred, 2, False, sample_weight)


def d2_tweedie_score(y_true, y_pred, *, sample_weight=None, power=0):
    """Fraction of deviance explained relative to predicting the weighted mean."""
    return _tweedie(y_true, y_pred, power, True, sample_weight)
