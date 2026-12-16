"""Polynomial expansion uses the storage of the rows being transformed."""
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from sklearn_rust import PolynomialFeatures


def test_dense_polynomials_with_only_numpy():
    # A fresh interpreter keeps imports by pytest or other tests out of the check.
    code = """
import sys
sys.modules["scipy"] = sys.modules["sklearn"] = None
import numpy as np
from sklearn_rust import PolynomialFeatures

poly = PolynomialFeatures()
assert not hasattr(poly, "powers_")
np.testing.assert_array_equal(poly.fit_transform([[2., 3.]]), [[1., 2., 3., 4., 6., 9.]])
np.testing.assert_array_equal(poly.powers_[-2], [1, 1])
np.testing.assert_array_equal(poly.transform(np.array([[-3, 2]])), [[1., -3., 2., 9., -6., 4.]])
with np.testing.assert_raises(ValueError):
    poly.transform([[1.]])
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize("storage", ["csr_matrix", "csc_matrix"])
def test_polynomial_output_follows_query_storage(storage):
    sparse = pytest.importorskip("scipy.sparse")
    matrix = getattr(sparse, storage)
    x = [[1., 0.], [0., 2.]]
    q = [[0., 0.], [2., -3.]]
    expected = [[1., 0., 0., 0., 0., 0.], [1., 2., -3., 4., -6., 9.]]
    poly = PolynomialFeatures().fit(x)
    z = poly.transform(matrix(q))
    assert sparse.isspmatrix_csr(z)
    assert_array_equal(z.toarray(), expected)
    assert_array_equal(poly.fit(matrix(x)).transform(q), expected)
    with pytest.raises(ValueError):
        poly.transform(matrix([[1.]]))


@pytest.mark.parametrize("degree,interactions,bias", [
    (0, False, True), (2, False, True), ((2, 3), False, False), ((1, 4), True, True),
])
def test_powers_are_fresh_snapshots_of_the_fitted_plan(degree, interactions, bias):
    from sklearn.exceptions import NotFittedError
    from sklearn.preprocessing import PolynomialFeatures as Reference

    options = dict(degree=degree, interaction_only=interactions, include_bias=bias)
    model = PolynomialFeatures(**options)
    ref = Reference(**options)
    with pytest.raises(NotFittedError):
        _ = model.powers_
    for x in ([[1., 0., 3.]], [[0., -2.]]):
        model.fit(x)
        ref.fit(x)
        before = model.powers_
        assert_array_equal(before, ref.powers_, strict=True)
        before[:] = 42
        assert_array_equal(model.powers_, ref.powers_, strict=True)
        assert_array_equal(model.transform(x), ref.transform(x))
        assert not any(isinstance(v, np.ndarray) for v in vars(model).values())


@pytest.mark.skipif(np.intp(0).itemsize < 8, reason="more than 2**32 output columns")
def test_sparse_polynomial_plan_outlives_an_unrepresentable_exponent_table():
    from scipy import sparse

    # Output width fits int64; multiplying it by the input width overflows
    # usize, so an explicit request fails before any dense allocation.
    width = 10_000_000
    x = sparse.csr_matrix(([1., 4.], [2, 3], [0, 2]), shape=(1, width))
    q = sparse.csr_matrix(([2., -3.], [0, width - 1], [0, 2, 2]), shape=(2, width))
    model = PolynomialFeatures().fit(x)
    assert model.n_output_features_ == 50_000_015_000_001
    with pytest.raises(ValueError, match="too large"):
        _ = model.powers_
    z = model.transform(q)
    assert z.format == "csr"
    assert z.shape == (2, model.n_output_features_)
    assert_array_equal(z.indptr, [0, 6, 7])
    assert_array_equal(z.indices, [0, 1, width, width + 1, 2 * width, z.shape[1] - 1, 0])
    assert_array_equal(z.data, [1., 2., -3., 4., -6., 9., 1.])
