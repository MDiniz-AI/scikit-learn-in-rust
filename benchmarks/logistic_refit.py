"""Compare optimization steps and final solutions when refitting an L2 model."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import warnings

from workload_curve import cpu_name  # Pin the thread budgets before importing NumPy.

import numpy as np
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression as Reference
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn_rust import LogisticRegression, _native


OPTIONS = dict(max_iter=1000, tol=1e-7, solver="lbfgs")


def compare(load):
    x, y = load(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=638)
    scale = StandardScaler().fit(x[train])
    x, q = scale.transform(x[train]), scale.transform(x[test])
    y, truth = y[train], y[test]
    # Always restart from alpha=1. Chaining the refits would change the comparison.
    starts = {key: ctor(alpha=1., **OPTIONS).fit(x, y)
              for key, ctor in (("rust", LogisticRegression), ("sklearn", Reference))}
    for alpha in (1., 1.1, 100.):
        results, probabilities, objectives = {}, {}, []
        for key, initial in starts.items():
            for warm in (False, True):
                name = key + ("_warm" if warm else "_cold")
                model = deepcopy(initial).set_params(alpha=alpha, warm_start=warm).fit(x, y)
                np.testing.assert_array_equal(model.classes_, np.unique(y))
                loss = -model.predict_log_proba(x)[np.arange(len(y)), y].sum()
                objective = float((loss + .5 * alpha * np.square(model.coef_).sum()) / len(y))
                if key == "rust":
                    np.testing.assert_allclose(objective, model.loss_, rtol=1e-12)
                objectives.append(objective)
                p = probabilities[name] = model.predict_proba(q)
                results[name] = dict(steps=int(model.n_iter_[0]), objective=objective,
                                     accuracy=float(np.mean(p.argmax(axis=1) == truth)),
                                     log_loss=float(log_loss(truth, p)), sha256=sha256(p.tobytes()).hexdigest())
        gap = max(objectives) - min(objectives)
        if gap > 1e-7:
            raise ValueError(f"solutions disagree at alpha={alpha}: objective spread {gap}")
        for name, p in probabilities.items():
            results[name]["max_gap_vs_sklearn_cold"] = float(np.max(abs(p - probabilities["sklearn_cold"])))
        yield dict(dataset=load.__name__[5:], shape=[*x.shape, len(q)], alpha=alpha, results=results,
                   objective_spread=gap, rust_refit_gap=float(np.max(abs(
                       probabilities["rust_warm"] - probabilities["rust_cold"]))))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        print(json.dumps(dict(cpu=cpu_name(), threads=1, seed=638, numpy=np.__version__,
                              sklearn=sklearn.__version__, options=OPTIONS,
                              runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                              extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest())))
        for load in (load_breast_cancer, load_digits):
            for row in compare(load):
                print(json.dumps(row, allow_nan=False))
