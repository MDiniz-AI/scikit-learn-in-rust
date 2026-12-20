"""Disjoint median fits: matched solver controls and a pickup-only Taxi recipe."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys

from workload_curve import cpu_name, engine_orders
from atlas.builds import check_builds
from atlas.case import Case, raw
from atlas.transport import taxi_pickups
from atlas.worker import pack

import numpy as np
import psutil
import scipy
from scipy.sparse import csr_matrix
import sklearn


HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / "docs/research/benchatlas-v4/screen.jsonl"
FORWARDED = "Unrecognized options detected: {'threads': 1}. These will be passed to HiGHS verbatim."
MEDIAN = dict(quantile=.5, alpha=0., fit_intercept=False)


def runner_hash():
    files = [Path(__file__), HERE / "benchatlas.py", HERE / "workload_curve.py",
             *sorted((HERE / "atlas").glob("*.py"))]
    return sha256(b"".join(path.read_bytes() for path in files)).hexdigest()


def one_hot(ids, width):
    return csr_matrix((np.ones(len(ids)), ids, np.arange(len(ids) + 1)), shape=(len(ids), width))


def control(width):
    """Every column has an odd number of distinct responses and a unique median."""
    rng = np.random.default_rng(649 + width)
    y = rng.normal(size=(width, 31)) + np.linspace(-3., 3., width)[:, None]
    order = rng.permutation(y.size)
    query = rng.integers(width, size=4096)
    return Case(f"groups-{width}", "median", "mae", one_hot(order // 31, width),
                y.ravel()[order], one_hot(query, width), np.median(y, axis=1)[query],
                dict(seed=649 + width, rows_per_group=31))


def measure_case(args, case, builds, rng, out, *, paired=False, reference=None):
    data, nnz = pack(case)
    ridge = case.model == "ridge"
    options = dict(alpha=1.) if ridge else MEDIAN
    rust_options = options if ridge else dict(options, max_iter=max(10_000, case.x.shape[1]))
    sklearn_options = dict(options, solver_options={"threads": 1}) if paired else None
    config = dict(estimator="Ridge" if ridge else "QuantileRegressor", options=options,
                  module="linear_model", method="predict", repeats=args.repeats,
                  shape=[*case.x.shape, case.q.shape[0]], targets=case.y.shape, nnz=nnz,
                  check_bytecode=True)
    engines = ["baseline", "rust", "sklearn"] if paired else ["rust"]
    trials, scores = [], {}
    for order in engine_orders(engines, args.rounds, rng, True):
        trial = {}
        for engine in order:
            settings = sklearn_options if engine == "sklearn" else rust_options
            command = [sys.executable, "-B", HERE / "benchatlas.py", "--worker", engine,
                       json.dumps(dict(config, options=settings))]
            if engine == "baseline":
                command.append(args.baseline.resolve())
            info, values = subprocess.check_output(command, input=data, timeout=240).split(b"\n", 1)
            trial[engine] = record = json.loads(info)
            if any(engine != "sklearn" or warning != FORWARDED for warning in record["warnings"]):
                raise ValueError(record["warnings"])
            prediction = np.frombuffer(values, "<f8")
            if prediction.shape != case.truth.shape or not np.isfinite(prediction).all():
                raise ValueError("invalid prediction")
            digest = sha256(values).hexdigest()
            if reference is not None:
                np.testing.assert_array_equal(prediction, reference)
            if scores.setdefault(engine, digest) != digest:
                raise ValueError(f"{case.name}: predictions changed across rounds")
        check_builds(trial, builds, False)
        if paired:
            costs = [t["objective"] for t in trial.values()]
            np.testing.assert_allclose(costs, costs[0], rtol=0, atol=1e-12)
        trials.append(trial)
    result = dict(name=case.name, config=config, rust_options=rust_options, sklearn_options=sklearn_options,
                  inputs_sha256=sha256(data).hexdigest(), source=case.source,
                  reference_sha256=sha256(reference.astype("<f8")).hexdigest() if reference is not None else None,
                  outputs_sha256=scores, trials=trials)
    print(json.dumps(result, allow_nan=False), file=out, flush=True)
    for engine in engines:
        elapsed = [median(t[engine][p]["median_ms"] for t in trials) for p in ("fit", "predict")]
        peak = max(t[engine][p]["peak_mib"] for t in trials for p in ("fit", "predict"))
        print(case.name, engine, f"{elapsed[0]:.3f} / {elapsed[1]:.3f} ms, {peak:.1f} MiB", flush=True)
    return prediction


def taxi_design(case, training, queries, by_time):
    """Encode joint keys and independently group raw columns for a lower-median check."""
    import pandas as pd
    from sklearn.preprocessing import OneHotEncoder

    def keys(rows):
        zone, weekday, hour = rows.astype(np.int64, copy=False).T
        if by_time:
            return zone * 48 + hour * 2 + (weekday >= 5), [zone, hour, weekday >= 5]
        return zone, [zone]

    ids, columns = keys(training)
    wanted, query_columns = keys(queries)
    encoder = OneHotEncoder(handle_unknown="ignore")
    x = encoder.fit_transform(ids[:, None])
    q = encoder.transform(wanted[:, None])
    # The order statistic matches the lower endpoint for positive targets.
    groups = pd.Series(case.y).groupby(columns)
    index = pd.MultiIndex.from_arrays(query_columns) if by_time else query_columns[0]
    reference = groups.quantile(.5, interpolation="lower").reindex(index, fill_value=0.).to_numpy()
    counts = q @ np.bincount(x.indices, minlength=x.shape[1])
    np.testing.assert_array_equal(counts, groups.size().reindex(index, fill_value=0).to_numpy())
    name = "taxi-cell" if by_time else "taxi-zone"
    return replace(case, name=name, model="median", x=x, q=q), reference, counts


def taxi(args, builds, rng, out):
    case, training, queries, zone, cell = taxi_pickups(*raw(args.atlas, "taxi"))
    frozen, = (r for r in map(json.loads, SCREEN.read_bytes().splitlines()[1:]) if r["name"] == "taxi")
    data, nnz = pack(case)
    identity = dict(sha256=sha256(data).hexdigest(), truth_sha256=sha256(case.truth.astype("<f8")).hexdigest(),
                    shape=[*case.x.shape, len(queries)], source=case.source, nnz=nnz, options=dict(alpha=1.),
                    naive=case.naive)
    del data
    if any(frozen[k] != v for k, v in identity.items()):
        raise ValueError("Taxi inputs, holdout or embargo differ from v4")
    ridge = measure_case(args, case, builds, rng, out)
    if sha256(ridge).hexdigest() != frozen["quality"]["rust"]["sha256"]:
        raise ValueError("Taxi Ridge predictions differ from v4")
    prediction = np.full(len(queries), np.quantile(case.y, .5, method="lower"))
    scores = {"ridge": errors(case.truth, ridge), "zone-midpoint": errors(case.truth, zone),
              "cell-midpoint": errors(case.truth, cell)}
    for by_time in (False, True):
        design, reference, counts = taxi_design(case, training, queries, by_time)
        values = measure_case(args, design, builds, rng, out, reference=reference)
        minimum = 30 if by_time else 1
        use = counts >= minimum
        prediction[use] = values[use]
        scores[design.name] = dict(errors(case.truth, prediction), min_train=minimum,
                                   fallback_rows=int((~use).sum()))
    print(json.dumps(dict(taxi=identity, scores=scores), allow_nan=False), file=out)
    print(scores)


def errors(truth, values):
    error = abs(truth - values)
    p90, p99 = np.quantile(error, [.9, .99])
    return dict(mae=float(error.mean()), p90=float(p90), p99=float(p99), sha256=sha256(values).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, help="also measure the separate January Taxi recipe")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--old-revision", required=True)
    parser.add_argument("--new-revision", required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.repeats < 1:
        parser.error("use even rounds >= 4 and positive repeats")
    header = dict(cpu=cpu_name(), host=platform.platform(), threads=1, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  psutil=psutil.__version__,
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                  seed=649, rounds=args.rounds, repeats=args.repeats, runner_sha256=runner_hash(),
                  screen_sha256=sha256(SCREEN.read_bytes()).hexdigest())
    if args.atlas:
        import pandas
        import pyarrow
        header.update(pandas=pandas.__version__, pyarrow=pyarrow.__version__)
    builds, rng = {}, random.Random(header["seed"])
    with args.output.open("x") as out:
        print(json.dumps(header), file=out, flush=True)
        for size in (32, 128):
            sample = control(size)
            measure_case(args, sample, builds, rng, out, paired=True, reference=sample.truth)
        if args.atlas:
            taxi(args, builds, rng, out)
        if runner_hash() != header["runner_sha256"]:
            raise ValueError("runner changed during recording")
