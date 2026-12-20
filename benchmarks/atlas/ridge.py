"""Independent sparse Ridge reference for the indicator controls and Rossmann."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits


def sparse_reference(case):
    # No dense n-by-p allocation and no contribution to the worker clocks.
    with threadpool_limits(limits=1):
        x, y, q = case.x, case.y, case.q
        n, p = x.shape
        gram = (x.T @ x).tocsr()
        sums = np.asarray(x.sum(axis=0)).ravel()
        mean_x = sums / n
        mean_y = np.mean(y)
        rhs = x.T @ (y - mean_y) - mean_x * (y - mean_y).sum()
        diagonal = gram.diagonal() - sums * mean_x + 1.
        iterations = 0

        def apply(w):
            return gram @ w - sums * (mean_x @ w) + w

        def step(_):
            nonlocal iterations
            iterations += 1

        operator = LinearOperator((p, p), matvec=apply, dtype=float)
        preconditioner = LinearOperator((p, p), matvec=lambda z: z / diagonal, dtype=float)
        coef, info = cg(operator, rhs, M=preconditioner, rtol=1e-14, atol=0.,
                        maxiter=4000, callback=step)
        residual = np.max(np.abs(rhs - apply(coef)))
        if info != 0 or residual > 1e-7 or not np.isfinite(residual):
            raise ValueError(f"independent solve did not converge: {info}, residual {residual:.3g}")
        return (q @ coef) + (mean_y - mean_x @ coef), residual, iterations, gram.nnz
