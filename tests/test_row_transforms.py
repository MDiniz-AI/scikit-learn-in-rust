"""A zero can be explicit, implicit, or the result of combining two entries."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import preprocessing
from sklearn.base import clone
from sklearn.utils import get_tags
from sklearn.utils.validation import check_is_fitted

import sklearn_rust as rust


RULES = [("Normalizer", {"norm": norm}) for norm in ("l1", "l2", "max")]
RULES.append(("Binarizer", {"threshold": 3.}))


@pytest.mark.parametrize("name,params", RULES)
@pytest.mark.parametrize("container", [sparse.csr_array, sparse.csr_matrix,
                                       sparse.csc_array, sparse.csc_matrix, sparse.coo_array])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_sparse_row_maps_without_a_fit(name, params, container, dtype):
    x = container(sparse.csr_matrix((np.array([-3, 0, 4, 3, -2], dtype),
                                     [0, 1, 3, 1, 2], [0, 3, 3, 5, 5]), shape=(4, 5)))
    original = x.copy()
    rule = getattr(rust, name)(**params)
    check_is_fitted(rule)
    assert get_tags(rule).input_tags.sparse and not get_tags(rule).requires_fit
    ref = getattr(preprocessing, name)(**params)
    for copy in (True, False):
        expected_input = original.copy()
        expected = ref.transform(expected_input, copy=copy)
        out = rule.transform(x, copy=copy)
        assert (out is x) == (expected is expected_input)
        assert out.format == expected.format and out.dtype == expected.dtype
        assert isinstance(out, sparse.sparray) == isinstance(x, sparse.sparray)
        assert_array_equal(out.indptr, expected.indptr)
        assert_array_equal(out.indices, expected.indices)
        assert_allclose(out.data, expected.data, rtol=1e-6 if dtype == np.float32 else 1e-15)
        if out is not x:
            assert_array_equal(x.toarray(), original.toarray())


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_fitted_width_and_copy_override_survive_reload(name, restore):
    rule = getattr(rust, name)(copy=False)
    x = sparse.csr_matrix([[-3., 0., 4.]])
    fitted = restore(rule.fit(x))
    assert clone(fitted).get_params() == getattr(preprocessing, name)(copy=False).get_params()
    assert_array_equal(fitted.get_feature_names_out(), ["x0", "x1", "x2"])
    assert fitted.transform(x, copy=True) is not x
    assert_array_equal(x.data, [-3., 4.])
    assert fitted.transform(x) is x
    assert_allclose(x.toarray(), [[0., 0., 1.]] if name == "Binarizer" else [[-.6, 0., .8]])
    with pytest.raises(ValueError):
        fitted.transform(sparse.csr_matrix([[1., 2.]]))
    for bad in (np.nan, np.inf):
        dirty = sparse.csr_array([[0., 1., bad]])
        for op in (fitted.transform, fitted.fit):
            with pytest.raises(ValueError):
                op(dirty)
            assert_array_equal(dirty.data, [1., bad])
    assert fitted.n_features_in_ == 3


@pytest.mark.parametrize("name,params", RULES)
def test_coalescing_duplicate_columns_is_private(name, params):
    # Two threes at column 2 add to six, which exceeds the threshold.
    x = sparse.csr_matrix(([3., -2., 3.], [2, 0, 2], [0, 3, 3]), shape=(2, 4))
    rule = getattr(rust, name)(copy=False, **params)
    expected = getattr(preprocessing, name)(**params).transform(x.toarray())
    out = rule.fit_transform(x)
    assert out is not x and out.has_canonical_format
    assert_allclose(out.toarray(), expected, rtol=1e-15)
    assert_array_equal(x.data, [3., -2., 3.])
    assert_array_equal(x.indices, [2, 0, 2])
    x = x.tocsr(copy=True)
    x.sum_duplicates()
    x.data.flags.writeable = False
    out = rule.transform(x)
    assert out is not x and out.data.flags.writeable
    assert_array_equal(x.data, [-2., 6.])
    assert_allclose(out.toarray(), expected, rtol=1e-15)


@pytest.mark.parametrize("name,params", RULES)
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
def test_dense_writeback_never_writes_to_padding_or_truncates_a_norm(name, params, dtype):
    x = np.full((2, 6), 17, dtype)
    view = x[::-1, ::2]
    view[:] = [[3, 0, 4], [0, 0, 0]]
    ref = getattr(preprocessing, name)(**params).transform(view)
    rule = getattr(rust, name)(**params)
    out = rule.transform(view, copy=False)
    assert (out is view) == (view.dtype == ref.dtype)
    assert_array_equal(out, ref, strict=True)
    assert_array_equal(x[:, 1::2], 17)
    if out is not view:
        assert_array_equal(view[0], [3, 0, 4])
    view.flags.writeable = False
    assert rule.transform(view, copy=False) is not view


def test_negative_threshold_would_fill_every_absent_cell():
    x = sparse.csr_array([[0., 1., -2.]], dtype=np.float32)
    rule = rust.Binarizer(threshold=-1e-100, copy=False).fit(x)
    with pytest.raises(ValueError, match="threshold"):
        rule.transform(x)
    with pytest.raises(ValueError, match="threshold"):
        rule.fit_transform(x[:, :2])
    assert rule.n_features_in_ == 3
    assert_array_equal(x.data, [1., -2.])
    assert_array_equal(rule.set_params(threshold=-1).transform(x.toarray()), [[1., 1., 0.]])
    rule.set_params(threshold=-0.)
    assert rule.transform(x) is x
    assert_array_equal(x.indices, [1])


@pytest.mark.parametrize("threshold", [.1, np.float64(.1)])
def test_narrow_threshold_equality_before_promotion(threshold):
    dense = np.array([[.1, np.nextafter(np.float32(.1), np.float32(1))]], dtype=np.float32)
    for x in [dense, sparse.csc_array(dense)]:
        actual = rust.Binarizer(threshold=threshold).transform(x)
        expected = preprocessing.Binarizer(threshold=threshold).transform(x)
        if sparse.issparse(x):
            actual, expected = actual.toarray(), expected.toarray()
        assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("dtype,base", [(np.int64, 2**53), (np.uint64, 2**63)])
@pytest.mark.parametrize("container", [sparse.csr_array, sparse.csc_matrix])
def test_sparse_integer_comparison_retains_the_count_just_above_a_tie(dtype, base, container):
    values = np.array([[0, base - 1, base, base + 1, base + 2]], dtype=dtype)
    for threshold in (base - 1, base, base + 1, dtype(base), float(base)):
        ref = preprocessing.Binarizer(threshold=threshold)
        rule = rust.Binarizer(threshold=threshold, copy=False)
        x = container(values)
        expected = ref.transform(x)
        assert rule.transform(x) is x
        assert_array_equal(x.toarray(), expected.toarray(), strict=True)
        # The dense reference deliberately compares in floating point.
        assert_array_equal(rule.transform(values.copy()), ref.transform(values), strict=True)


@pytest.mark.parametrize("threshold", [np.float16(2**11), np.float16(65504), np.float32(2**24)])
def test_numpy_scalar_sets_dense_integer_comparison_precision(threshold):
    x = np.array([[int(threshold), int(threshold) + 1, int(threshold) + 2, 3_000_000]])
    ref = preprocessing.Binarizer(threshold=threshold)
    with np.errstate(over="ignore"):
        expected = ref.transform(x)
    assert_array_equal(rust.Binarizer(threshold=threshold).transform(x), expected, strict=True)


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_dense_nonfinite_refit_and_transform_are_transactional(name):
    rule = getattr(rust, name)(copy=False).fit([[3., 4.]])
    for bad in [np.nan, np.inf]:
        invalid = np.array([[3., bad]])
        for op in [rule.fit, rule.transform, rule.fit_transform]:
            with pytest.raises(ValueError, match="NaN|inf"):
                op(invalid)
            assert_array_equal(invalid, [[3., bad]])
        with pytest.raises(ValueError):
            rule.fit([[bad]])
        assert rule.n_features_in_ == 2


@pytest.mark.parametrize("name", ["Binarizer", "Normalizer"])
def test_fit_transform_replaces_prior_width_and_keeps_the_input_sparse(name):
    rule = getattr(rust, name)(copy=False).fit([[3., 4.]])
    x = sparse.csr_array(([-3., 4.], [0, 2**32], [0, 2, 2]), shape=(2, 2**32 + 1))
    assert rule.fit_transform(x) is x
    assert rule.n_features_in_ == 2**32 + 1
    assert x.indices[-1] == 2**32
    assert_array_equal(x.indptr, [0, x.nnz, x.nnz])
    assert_allclose(x.data, [1.] if name == "Binarizer" else [-.6, .8])


def test_tall_csc_checks_columns_without_converting_empty_rows():
    x = sparse.csc_array(([-3., 4.], [0, 2**32], [0, 2, 2]), shape=(2**32 + 1, 2))
    rule = rust.Binarizer(copy=False).fit(x)
    assert rule.n_features_in_ == 2
    assert rule.transform(x) is x
    assert_array_equal(x.indptr, [0, 1, 1])
    assert_array_equal(x.indices, [2**32])
    assert_array_equal(x.data, [1.])


@pytest.mark.parametrize("bad", [rust.Normalizer("unknown"), rust.Binarizer(threshold=np.inf),
                                 rust.Binarizer(threshold=10**400), rust.Binarizer(copy=1),
                                 rust.Normalizer(copy="no")])
def test_invalid_options_fail_before_storing_width_or_mutating_input(bad):
    x = sparse.csr_matrix([[-3., 4.]])
    with pytest.raises(ValueError):
        bad.fit(x)
    assert not hasattr(bad, "n_features_in_")
    with pytest.raises(ValueError):
        bad.transform(x)
    assert_array_equal(x.data, [-3., 4.])
