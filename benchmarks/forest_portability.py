"""Check tree structure and predictions on one byte-identical housing split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from forest_gap import housing, rmse


FIXTURE = Path(__file__).resolve().parents[1] / "docs/research/curves-e3e5f13/x86_64"


def inputs():
    report = json.loads((FIXTURE / "forest.json").read_bytes())
    data = (FIXTURE / "forest.f64le").read_bytes()
    return report["split_sha256"], housing(data, report)


def digest(a, dtype):
    return sha256(np.asarray(a, dtype=dtype).tobytes()).hexdigest()


def record(output):
    split, (x, y, q, truth) = inputs()
    result = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        split_sha256=split, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
    )
    output.mkdir(parents=True, exist_ok=False)
    # Only the training response changes. Binary32 targets, promoted back to
    # binary64, leave more room for exact weighted sums with integer counts.
    for name, response in [("original", y), ("rounded", y.astype("<f4").astype("<f8"))]:
        trials = []
        for seed in range(42, 50):
            forest = RandomForestRegressor(n_estimators=16, max_depth=10, max_features=1.,
                                           random_state=seed, n_jobs=1).fit(x, response)
            guesses = forest.predict(q)
            draws = np.asarray(forest.estimators_samples_, dtype="<u4")
            structure = sha256()
            snapshot = {}
            for i, estimator in enumerate(forest.estimators_):
                tree = estimator.tree_
                for field, dtype in [("feature", "<i4"), ("threshold", "<f8"),
                                     ("children_left", "<i4"), ("children_right", "<i4")]:
                    values = np.asarray(getattr(tree, field), dtype=dtype)
                    structure.update(values.tobytes())
                    if seed == 42 and name == "original":
                        snapshot[f"{i}_{field}"] = values
                if seed == 42 and name == "original":
                    snapshot[f"{i}_value"] = tree.value[:, 0, 0]
            if snapshot:
                np.savez_compressed(output / "seed42.npz", draws=draws, **snapshot)
            trials.append(dict(
                seed=seed, draws_sha256=digest(draws, "<u4"),
                structure_sha256=structure.hexdigest(),
                predictions_sha256=digest(guesses, "<f8"), rmse=rmse(guesses, truth),
            ))
        result[name] = dict(targets_sha256=digest(response, "<f8"),
                            max_change=float(abs(response - y).max()), trials=trials)
    for a, b in zip(result["original"]["trials"], result["rounded"]["trials"], strict=True):
        if a["draws_sha256"] != b["draws_sha256"]:
            raise ValueError("rounding targets changed bootstrap rows")
        print(a["seed"], a["rmse"], b["rmse"], a["draws_sha256"][:12])
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for scores and the seed-42 trace")
    with threadpool_limits(limits=1):
        record(parser.parse_args().output)
