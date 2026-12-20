"""Freeze logistic penalties on growing training windows, then score the later holdouts."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import subprocess
import sys

# Pin threads before importing the numerical libraries.
import benchatlas
from atlas.builds import check_builds
from atlas.case import Case, quality, raw, standardize
from atlas.commerce import ieee_frame
from atlas.prepared import checked_file
from atlas.tabular import encode
import numpy as np
import pandas as pd
import psutil
import scipy
import sklearn
from sklearn import metrics
from sklearn_rust import metrics as native


ALPHAS = (100., 10., 1., .1)
ENGINES = ("rust", "sklearn")
TASKS = {"fraud": "average_precision", "ieee": "roc_auc"}
TIGHT = dict(tol=1e-7, max_iter=1000)


def windows(times):
    """Training prefixes and disjoint next blocks. Keep a boundary tie on the right."""
    if not len(times) or not np.isfinite(times).all() or np.any(times[1:] < times[:-1]):
        raise ValueError("expected finite chronological timestamps")
    cuts = [int(times.searchsorted(times[len(times) * p // 100])) for p in (55, 70, 85)]
    if not 0 < cuts[0] < cuts[1] < cuts[2] < len(times):
        raise ValueError("time ties left an empty window")
    return zip(cuts, [*cuts[1:], len(times)])


def training(root, row):
    source = row["source"]
    if row["name"] == "fraud":
        profile = json.loads((root / "docs/datasets/fraud/stats.json").read_bytes())["rust_profile"]
        directory = root / "data/prepared/fraud" / source["revision"]
        hashes = {}
        data = checked_file(directory, profile, "train", "csv", hashes)
        if hashes["train.csv"] != source["hashes"]["train.csv"]:
            raise ValueError("changed training transactions")
        # The prepared training CSV has no missing or categorical features.
        stream = BytesIO(data)
        columns = stream.readline().decode().strip().split(",")
        values = np.loadtxt(stream, delimiter=",", quotechar='"')
        if not np.isfinite(values).all() or columns[0] != "Time" or columns[-1] != "target":
            raise ValueError("expected complete transactions with Time first and target last")
        return values[:, 0], values[:, :-1], values[:, -1]

    archive, info = raw(root, "ieee")
    if info["hashes"] != source["hashes"]:
        raise ValueError("changed IEEE archive")
    frame = ieee_frame(archive)
    frame = frame.loc[frame.TransactionDT < source["boundary"]].copy()
    if not frame.index.is_unique:
        raise ValueError("duplicate training transactions")
    y = frame.pop("isFraud").to_numpy()
    return frame.TransactionDT.to_numpy(), frame, y


def folds(root, row):
    times, x, y = training(root, row)
    if len(x) != row["shape"][0]:
        raise ValueError("changed training split")
    for end, stop in windows(times):
        if isinstance(x, pd.DataFrame):
            # Numeric medians and one-hot levels are learned before the boundary.
            train, valid = encode(x.iloc[:end], x.iloc[end:stop])
        else:
            train, valid = x[:end], x[end:stop]
        a, b = standardize(train, valid)
        period = dict(train_end=int(times[end - 1]), valid_start=int(times[end]),
                      valid_end=int(times[stop - 1]))
        yield Case(row["name"], "linear", row["metric"], a, y[:end], b, y[end:stop], period)


def inputs(case):
    for labels in (case.y, case.truth):
        np.testing.assert_array_equal(np.unique(labels), [0, 1])
    payload, _ = benchatlas.worker.pack(case)
    identity = dict(name=case.name, metric=case.metric, shape=[*case.x.shape, len(case.q)],
                    sha256=sha256(payload).hexdigest(),
                    truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest())
    return identity, payload


def measure(case, payload, engine, options, builds, *, validation):
    method = "decision_function" if validation else "predict_proba"
    config = dict(module="linear_model", estimator="LogisticRegression", method=method,
                  options=options, repeats=2, record_cpu=True, check_bytecode=True,
                  shape=[*case.x.shape, len(case.q)], nnz=[], targets=case.y.shape)
    command = [sys.executable, "-B", benchatlas.__file__, "--worker", engine, json.dumps(config)]
    header, values = subprocess.check_output(command, input=payload, timeout=600).split(b"\n", 1)
    trial = json.loads(header)
    check_builds({engine: trial}, builds, False)
    output = np.frombuffer(values, "<f8").reshape(trial["output_shape"])
    if validation:
        # Use margins, even when extreme probabilities would round to one.
        scores = output
        result = dict(score=getattr(metrics, case.metric + "_score")(case.truth, scores))
    else:
        scores = output[:, 1]
        result = quality(case, output)
    direct = getattr(native, case.metric + "_score")(case.truth, scores)
    np.testing.assert_allclose(result["score"], direct, rtol=0, atol=1e-12)
    return dict(**trial, options=options, **result, native_score=direct,
                result_sha256=sha256(values).hexdigest())


def winners(records):
    """Compute winners only from complete validation grids. First maximum wins."""
    if [r["name"] for r in records] != [name for name in TASKS for _ in range(3)]:
        raise ValueError("expected three training windows per dataset")
    choices = {}
    for name in TASKS:
        rows = [r for r in records if r["name"] == name]
        choices[name] = {}
        for engine in ENGINES:
            paths = [[trial[engine] for trial in r["trials"]] for r in rows]
            for path in paths:
                if [t["options"] for t in path] != [dict(TIGHT, alpha=a) for a in ALPHAS]:
                    raise ValueError("incomplete penalty grid")
            scores = np.array([[t["score"] for t in path] for path in paths])
            if not np.isfinite(scores).all():
                raise ValueError("undefined validation score")
            mean = scores.mean(axis=0)
            choices[name][engine] = dict(means=mean.tolist(), alpha=ALPHAS[mean.argmax()])
    return choices


def select(root, rows, builds):
    for row in rows:
        for fold, case in enumerate(folds(root, row)):
            identity, payload = inputs(case)
            trials = []
            for i, alpha in enumerate(ALPHAS):
                order = ENGINES if (i + fold) % 2 == 0 else ENGINES[::-1]
                trials.append({e: measure(case, payload, e, dict(TIGHT, alpha=alpha), builds,
                                          validation=True) for e in order})
            yield dict(**identity, **case.source, trials=trials)


def evaluate(root, rows, choices, builds):
    for row in rows:
        case, = benchatlas.cases(root, row["name"], ["linear"])
        identity, payload = inputs(case)
        if any(row[k] != v for k, v in identity.items()) or row["source"] != case.source:
            raise ValueError("changed holdout inputs or target")
        trials = {}
        for role in ("default", "control", "selected"):
            results = {}
            for engine in (ENGINES[::-1] if role == "control" else ENGINES):
                alpha = choices[case.name][engine]["alpha"] if role == "selected" else 1.
                options = row["options"] if role == "default" else dict(TIGHT, alpha=alpha)
                trial = measure(case, payload, engine, options, builds, validation=False)
                if role == "default" and trial["result_sha256"] != row["quality"][engine]["sha256"]:
                    raise ValueError("default probabilities differ from the frozen screen")
                if role == "selected" and alpha == 1. and (
                        trial["result_sha256"] != trials["control"][engine]["result_sha256"]):
                    raise ValueError("repeated control probabilities differ")
                results[engine] = trial
            trials[role] = results
        yield dict(**identity, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, help="use saved selection and write holdout results")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    screen = args.screen.read_bytes()
    _, *records = map(json.loads, screen.splitlines())
    rows = [r for r in records if r["name"] in TASKS and r["model"] == "linear"]
    if [(r["name"], r["metric"]) for r in rows] != list(TASKS.items()):
        parser.error("expected frozen Fraud and IEEE logistic regression cases")
    directory = Path(__file__).parent
    scripts = [Path(__file__), Path(benchatlas.__file__), directory / "workload_curve.py",
               *sorted((directory / "atlas").glob("*.py"))]
    def runner():
        return sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest()

    host = dict(cpu=benchatlas.cpu_name(), host=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                pandas=pd.__version__, psutil=psutil.__version__, threads=1, repeats=2,
                runner_sha256=runner(), screen_sha256=sha256(screen).hexdigest(), revision=args.revision)
    builds = {}
    if args.holdout:
        data = args.selection.read_bytes()
        previous, *validation, saved = map(json.loads, data.splitlines())
        if previous != host or saved != winners(validation):
            raise ValueError("selection settings or winners changed")
        for fold in validation:
            for trial in fold["trials"]:
                check_builds(trial, builds, False)
        host["selection_sha256"] = sha256(data).hexdigest()
        results = evaluate(args.root, rows, saved, builds)
    else:
        results = select(args.root, rows, builds)
    with (args.holdout or args.selection).open("x") as f:
        def write(record):
            print(json.dumps(record, allow_nan=False), file=f, flush=True)
        write(host)
        collected = []
        for result in results:
            write(result)
            collected.append(result)
        if host["runner_sha256"] != runner():
            raise ValueError("runner changed during measurement")
        if not args.holdout:
            write(winners(collected))


if __name__ == "__main__":
    main()
