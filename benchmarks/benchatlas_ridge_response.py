"""Split a fitted RidgeClassifier response into binding and scoring costs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchatlas import cases
from workload_curve import cpu_name, measure

import numpy as np
from sklearn_rust import RidgeClassifier, _native
from sklearn_rust._base import _features
from threadpoolctl import threadpool_limits


def profile(case, repeats):
    train = np.ascontiguousarray(case.x)
    query = np.ascontiguousarray(case.q)
    model = RidgeClassifier().fit(train, case.y.astype(np.int64))
    del train
    native = model._fitted()
    for count in (1, 32, len(query)):
        q = query[:count]
        scores = q @ model.coef_.T + model.intercept_
        phases = {
            "input": lambda: _features(model._checked_matrix(q, model.n_features_in_)),
            "numpy_finite": lambda: np.isfinite(q).all(),
            "numpy_product": lambda: q @ model.coef_.T,
            "numpy_labels": lambda: model.classes_[scores.argmax(axis=1)],
            "predict": lambda: model.predict(q),
        }
        owned = _features(q)
        phases["native_margins"] = lambda: native.decision(owned)
        phases["native_labels"] = lambda: native.predict(owned)
        np.testing.assert_allclose(phases["native_margins"](), scores, atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(phases["predict"](), phases["numpy_labels"]())
        yield dict(dataset=case.name, query_shape=q.shape, query_sha256=sha256(q.tobytes()).hexdigest(),
                   phases={name: measure(fn, repeats)[0]["trials_ms"] for name, fn in phases.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    extension = sha256(Path(_native.__file__).read_bytes()).hexdigest()
    with args.output.open("x") as out, threadpool_limits(limits=1):
        print(json.dumps(dict(cpu=cpu_name(), threads=1, repeats=args.repeats, extension_sha256=extension)),
              file=out)
        for name in ("fashion", "arxiv"):
            case, = cases(args.atlas, name, None)
            for row in profile(case, args.repeats):
                print(json.dumps(row, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
