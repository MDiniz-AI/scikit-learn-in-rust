"""Replay both IsolationForest sampling modes on the same BenchAtlas splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchatlas import cases, quality, worker
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest as Reference
import sklearn_rust as rust
from threadpoolctl import threadpool_limits


def replay(case):
    payload, _ = worker.pack(case)
    options = dict(n_estimators=64, max_samples=256, contamination="auto", random_state=case.seed)
    results = {}
    for name, ctor in (("rust", rust.IsolationForest), ("sklearn", Reference)):
        runs = {}
        for bootstrap in (True, False):
            model = ctor(**options, bootstrap=bootstrap).fit(case.x)
            score = model.score_samples(case.q)
            if model.max_samples_ != min(256, case.x.shape[0]) or model.offset_ != -.5:
                raise ValueError("unexpected sample size or offset")
            np.testing.assert_array_equal(model.predict(case.q), np.where(score < -.5, -1, 1))
            runs[str(bootstrap).lower()] = dict(
                average_precision=quality(case, -score)["score"],
                score_sha256=sha256(np.asarray(-score, "<f8").tobytes()).hexdigest(),
            )
        results[name] = runs
    return dict(name=case.name, tag=case.tag, source=case.source, options=options,
                sha256=sha256(payload).hexdigest(),
                truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(),
                shape=[*case.x.shape, case.q.shape[0]], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream, threadpool_limits(limits=1):
        extension = sha256(Path(rust._native.__file__).read_bytes()).hexdigest()
        print(json.dumps(dict(sklearn=sklearn.__version__, numpy=np.__version__, threads=1,
                              extension_sha256=extension)), file=stream)
        for dataset in ("thyroid", "shuttle"):
            for case in cases(args.atlas, dataset, None):
                print(json.dumps(replay(case), allow_nan=False), file=stream, flush=True)
