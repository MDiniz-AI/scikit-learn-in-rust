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


def replay(case, fraction=None):
    payload, _ = worker.pack(case)
    options = dict(n_estimators=64, max_samples=256, contamination="auto", random_state=case.seed)
    if fraction is not None:
        options["max_features"] = fraction
    columns = None
    results = {}
    for name, ctor in (("rust", rust.IsolationForest), ("sklearn", Reference)):
        runs = {}
        for bootstrap in (True, False):
            model = ctor(**options, bootstrap=bootstrap).fit(case.x)
            score = model.score_samples(case.q)
            if model.max_samples_ != min(256, case.x.shape[0]) or model.offset_ != -.5:
                raise ValueError("unexpected sample size or offset")
            np.testing.assert_array_equal(model.predict(case.q), np.where(score < -.5, -1, 1))
            if fraction is not None:
                indices = np.asarray(model.estimators_features_, dtype="<i8")
                if indices.shape != (options["n_estimators"], max(1, int(case.x.shape[1] * fraction))):
                    raise ValueError("unexpected feature subset size")
                if columns is not None:
                    np.testing.assert_array_equal(indices, columns)
                columns = indices
            runs[str(bootstrap).lower()] = dict(
                average_precision=quality(case, -score)["score"],
                score_sha256=sha256(np.asarray(-score, "<f8").tobytes()).hexdigest(),
            )
        results[name] = runs
    row = dict(name=case.name, tag=case.tag, source=case.source, options=options,
               sha256=sha256(payload).hexdigest(),
               truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(),
               shape=[*case.x.shape, case.q.shape[0]], results=results)
    if columns is not None:
        row.update(features_per_tree=columns.shape[1], columns_sha256=sha256(columns.tobytes()).hexdigest())
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-half", type=Path, metavar="SAMPLING_JSONL",
                        help="reproduce the full-width recording first, then also draw half the columns")
    args = parser.parse_args()
    header = dict(sklearn=sklearn.__version__, numpy=np.__version__, threads=1,
                  extension_sha256=sha256(Path(rust._native.__file__).read_bytes()).hexdigest())
    if args.compare_half:
        raw = args.compare_half.read_bytes()
        original, *frozen = map(json.loads, raw.splitlines())
        for key in ("sklearn", "numpy", "threads"):
            if original[key] != header[key]:
                parser.error(f"changed sampling control: {key}")
        header.update(sampling_sha256=sha256(raw).hexdigest(),
                      runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        controls = {(r["name"], r["tag"]): r for r in frozen}
        if len(controls) != 6 or len(frozen) != 6:
            parser.error("expected six distinct full-width cases")
    with args.output.open("x") as stream, threadpool_limits(limits=1):
        print(json.dumps(header), file=stream)
        for dataset in ("thyroid", "shuttle"):
            for case in cases(args.atlas, dataset, None):
                row = replay(case)
                if args.compare_half:
                    if row != controls.pop((case.name, case.tag)):
                        raise ValueError(f"{case.name} {case.tag}: full-width control changed")
                    row["half_width"] = replay(case, .5)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        if args.compare_half and controls:
            raise ValueError("missing full-width cases")
