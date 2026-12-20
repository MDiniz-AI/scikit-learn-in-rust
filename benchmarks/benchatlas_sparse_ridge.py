"""Compare two Rust wheels and matched-tolerance scikit-learn on sparse Ridge.

Put the pinned BenchAtlas runner's benchmarks/ on PYTHONPATH. The synthetic
cases need no datasets; --atlas adds the published Rossmann holdout.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import platform
import random
from statistics import median
import subprocess
import sys

from benchatlas import __file__ as atlas_runner, cases, cpu_name, engine_orders, quality, worker
from atlas.case import Case
import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits


def synthetic(n, width):
    rng = np.random.default_rng(594)
    groups = 8
    # Common early levels and unused categories give a less uniform
    # diagonal than choosing all one-hot indices uniformly.
    levels = rng.integers(0, width // groups, size=(2, n + 563, groups)).min(axis=0)
    columns = levels + np.arange(groups) * (width // groups)
    x = csr_matrix((np.ones(columns.size), columns.ravel(), np.arange(0, columns.size + 1, groups)),
                   shape=(len(columns), width))
    signal = x @ rng.normal(size=width) + rng.normal(scale=.25, size=x.shape[0]) + 8.
    return Case("categorical", "ridge", "rmse", x[:n], signal[:n], x[n:], signal[n:],
                {"split": "first n rows; seed 594", "revision": "synthetic"}, tag=f"{n}x{width}")


def reference(case):
    # Independent check using vectorized sparse products. No dense
    # n-by-p allocation and no contribution to the worker clocks.
    with threadpool_limits(limits=1):
        x, y, q = case.x, case.y, case.q
        n, p = x.shape
        g = (x.T @ x).tocsr()
        sums = np.asarray(x.sum(axis=0)).ravel()
        m = sums / n
        mean = np.mean(y)
        rhs = x.T @ (y - mean) - m * (y - mean).sum()
        diag = g.diagonal() - sums * m + 1.
        iterations = 0

        def apply(w):
            return g @ w - sums * (m @ w) + w

        def step(_):
            nonlocal iterations
            iterations += 1

        a = LinearOperator((p, p), matvec=apply, dtype=float)
        preconditioner = LinearOperator((p, p), matvec=lambda z: z / diag, dtype=float)
        coef, info = cg(a, rhs, M=preconditioner, rtol=1e-14, atol=0., maxiter=4000, callback=step)
        residual = np.max(np.abs(rhs - apply(coef)))
        if info != 0 or residual > 1e-7 or not np.isfinite(residual):
            raise ValueError(f"independent solve did not converge: {info}, residual {residual:.3g}")
        return (q @ coef) + (mean - m @ coef), residual, iterations, g.nnz


def compare(case, args, rng):
    expect, residual, iterations, gram_nnz = reference(case)
    payload, nnz = worker.pack(case)
    config = dict(shape=[*case.x.shape, case.q.shape[0]], nnz=nnz,
                  targets=case.y.shape, estimator="Ridge", method="predict",
                  module="linear_model", repeats=args.repeats, options=dict(alpha=1.))
    trials, scores, errors = [], {}, {}
    for order in engine_orders(["baseline", "rust", "sklearn"], args.rounds, rng, True):
        trial = {}
        for e in order:
            params = config.copy()
            if e == "sklearn":
                params["options"] = dict(alpha=1., solver="lsqr", tol=1e-10)
            command = [sys.executable, atlas_runner, "--worker", e, json.dumps(params)]
            if e == "baseline":
                command.append(str(args.baseline.resolve()))
            data = subprocess.check_output(command, input=payload, timeout=180)
            header, encoded = data.split(b"\n", 1)
            trial[e] = json.loads(header)
            if trial[e]["warnings"]:
                raise ValueError(f"{case.name}: {e} warned: {trial[e]['warnings']}")
            v = np.frombuffer(encoded, "<f8", count=case.q.shape[0])
            digest = sha256(encoded).hexdigest()
            score = dict(quality(case, v), sha256=digest)
            if scores.setdefault(e, score) != score:
                raise ValueError(f"{case.name}: {e} predictions changed between rounds")
            errors[e] = float(np.max(np.abs(v - expect)))
        trials.append(trial)
    if not errors["rust"] <= args.error:
        raise ValueError(f"{case.name}: candidate exceeds {args.error:g} absolute error: {errors}")
    measured = dict(name=case.name, tag=case.tag, shape=config["shape"], nnz=nnz, quality=scores,
                    sha256=sha256(payload).hexdigest(),
                    truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(),
                    reference_abs_error=errors, reference_residual_inf=float(residual),
                    reference_iterations=iterations, gram_nnz=gram_nnz, trials=trials)
    print(case.name, case.tag, "input", measured["shape"], "Gram nnz", gram_nnz)
    for e in scores:
        fit, predict = [median(t[e][key]["median_ms"] for t in trials) for key in ("fit", "predict")]
        peak = max(t[e][phase]["peak_mib"] for t in trials for phase in ("fit", "predict"))
        print(e, f"{fit:.3f} / {predict:.3f} ms, {peak:.1f} MiB", scores[e]["score"], errors[e])
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--error", default=1e-8, type=float)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 != 0 or args.repeats < 1:
        parser.error("use an even number of rounds >= 4 and a positive repeat count")
    if not np.isfinite(args.error) or args.error <= 0.:
        parser.error("use a positive finite prediction error bound")
    rng = random.Random(594)
    with args.output.open("x") as out:
        print(json.dumps(dict(cpu=cpu_name(), host=platform.platform(), python=platform.python_version(),
                              sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__,
                              rounds=args.rounds,
                              repeats=args.repeats, threads=1, sklearn_tol=1e-10,
                              baseline_option="Ridge(alpha=1)", scoring="independent sparse normal equation",
                              runner_sha256=sha256(Path(atlas_runner).read_bytes()).hexdigest())),
              file=out)
        for n, p in [(12_000, 248), (120_000, 1024)]:
            print(json.dumps(compare(synthetic(n, p), args, rng), allow_nan=False), file=out, flush=True)
        if args.atlas:
            for case in cases(args.atlas, "rossmann", None):
                print(json.dumps(compare(case, args, rng), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
