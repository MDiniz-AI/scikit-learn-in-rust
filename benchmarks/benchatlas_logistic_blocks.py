"""Screen dense logistic query block sizes without using holdout features or labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys

from workload_curve import cpu_name, engine_orders, measure

import numpy as np
import psutil
from sklearn_rust import LogisticRegression, _native
from sklearn_rust._base import _features


# Rows, features and classes. Only the dimensions come from BenchAtlas.
SHAPES = {"santander": (40000, 200, 2), "porto": (119043, 57, 2),
          "fraud": (56962, 30, 2), "cover": (116203, 54, 7), "har": (2947, 561, 6)}
KIB = (0, 256, 1024, 2048, 4096)


def worker(name, kib, repeats):
    n, p, classes = SHAPES[name]
    rng = np.random.default_rng(640)
    x = rng.standard_normal((384, p))
    y = np.arange(len(x)) % classes
    model = LogisticRegression(alpha=20., max_iter=300).fit(x, y)
    if not model.converged_:
        raise ValueError("synthetic fit did not converge")
    q = rng.standard_normal((n, p))
    native = model._fitted()
    batch = kib * 1024 // (8 * p) if kib else n

    def query():
        rows = model._checked_matrix(q, model.n_features_in_)
        # Newer public wrappers already block large queries. Keep zero
        # as an independent full-input control on every installed wheel.
        if not kib:
            return native.scores(_features(rows), "probability")
        out = np.empty((n, classes))
        for i in range(0, n, batch):
            out[i:i + batch] = native.scores(_features(rows[i:i + batch]), "probability")
        return out

    stats, scores = measure(query, repeats)
    if scores.shape != (n, classes) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    np.testing.assert_allclose(scores.sum(axis=1), 1., rtol=0., atol=1e-12)
    return dict(kib=kib, rows_per_call=batch, sha256=sha256(scores).hexdigest(), **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.repeats < 1:
        parser.error("use at least two pairs of rounds and positive repeats")
    header = dict(cpu=cpu_name(), threads=1, numpy=np.__version__, psutil=psutil.__version__,
                  rounds=args.rounds, repeats=args.repeats, seed=640,
                  extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    rng = random.Random(640)
    with args.output.open("x") as out:
        print(json.dumps(header), file=out)
        for name, shape in SHAPES.items():
            trials = []
            for order in engine_orders(KIB, args.rounds, rng, True):
                trial = []
                for kib in order:
                    command = [sys.executable, __file__, "--worker", name, str(kib), str(args.repeats)]
                    trial.append(json.loads(subprocess.check_output(command, timeout=90)))
                trials.append(trial)
            if len({sample["sha256"] for trial in trials for sample in trial}) != 1:
                raise ValueError(f"{name}: blocking changed probabilities")
            print(json.dumps(dict(shape=shape, name=name, trials=trials), allow_nan=False),
                  file=out, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])), allow_nan=False))
    else:
        main()
