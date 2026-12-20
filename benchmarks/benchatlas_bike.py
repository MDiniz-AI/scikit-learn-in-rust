"""Compare calendar-only Ridge recipes on the chronological Bike Sharing split."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import warnings

from workload_curve import cpu_name, engine_orders, measure
from atlas import prepared, worker
from atlas.case import Case

import numpy as np
import scipy
import sklearn
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


RECIPES = ("calendar", "sparse", "hourly")
ENGINES = ("baseline", "rust", "sklearn")
SCREEN = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v2/screen.jsonl"


def columns(x, recipe):
    calendar = prepared.calendar(x)
    if recipe != "hourly":
        return calendar
    # Keep the shared hourly profile for previously unseen combinations.
    season, year, month, slot, holiday, weekday = calendar.T
    return np.column_stack((slot, slot + 48 * year, slot + 48 * season, month, holiday, weekday))


def hourly_lookup(x):
    """Build the same CSR as OneHotEncoder for the six bounded calendar fields."""
    # The largest code is 48 * 4 + 47 (season four, working day, 23:00).
    stride = 240
    offsets = stride * np.arange(6, dtype=np.int32)

    def keys(rows):
        values = columns(rows, "hourly")
        codes = values.astype(np.int32)
        if not np.array_equal(codes, values) or codes.min() < 0 or codes.max() >= stride:
            raise ValueError("expected bounded calendar codes")
        return codes + offsets

    train = keys(x)
    seen = np.bincount(train.ravel(), minlength=stride * len(offsets)) > 0
    width = int(seen.sum())
    index = np.full(len(seen), -1, dtype=np.int32)
    index[seen] = np.arange(width, dtype=np.int32)

    def matrix(codes):
        indices = index[codes]
        if indices.min() < 0:
            # Ignore unseen combinations without shifting the remaining columns.
            known = indices >= 0
            starts = np.r_[0, np.cumsum(known.sum(axis=1))]
            indices = indices[known]
        else:
            starts = np.arange(len(codes) + 1, dtype=np.int32) * len(offsets)
        return scipy.sparse.csr_matrix((np.ones(indices.size), indices.ravel(), starts),
                                       shape=(len(codes), width))

    return matrix(train), lambda q: matrix(keys(q))


def encode(x, recipe):
    if recipe == "lookup":
        return hourly_lookup(x)
    dense = recipe == "calendar"
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    train = encoder.fit_transform(columns(x, recipe))
    if dense:
        scaler = StandardScaler()
        train = scaler.fit_transform(train)

    def transform(q):
        query = encoder.transform(columns(q, recipe))
        return scaler.transform(query) if dense else query

    return train, transform


def reference(x, y, q):
    """Independent augmented least squares with an unpenalized intercept."""
    if scipy.sparse.issparse(x):
        x = x.toarray()
    center, mean = x.mean(axis=0), y.mean()
    a = np.vstack((x - center, np.eye(x.shape[1])))
    target = np.r_[y - mean, np.zeros(x.shape[1])]
    coef, _, rank, _ = np.linalg.lstsq(a, target, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("rank-deficient augmented system")
    return q @ coef + (mean - center @ coef)


def select(x, y):
    # Three consecutive 1,344-row blocks of observed hours, wholly within training.
    block = 8 * 7 * 24
    if len(x) <= 3 * block:
        raise ValueError("too few training hours")
    folds = []
    for start in range(len(x) - 3 * block, len(x), block):
        end = start + block
        errors = {}
        for recipe in RECIPES:
            train, transform = encode(x[:start], recipe)
            pred = reference(train, y[:start], transform(x[start:end]))
            errors[recipe] = float(np.mean(np.abs(y[start:end] - pred)))
        folds.append(dict(train=start, validation=block, mae=errors))
    means = {name: sum(f["mae"][name] for f in folds) / len(folds) for name in RECIPES}
    return dict(folds=folds, mean_mae=means, selected=min(means, key=means.get))


def run(config, baseline=None):
    engine, recipe = config["engine"], config["recipe"]
    if engine == "sklearn":
        from sklearn.linear_model import Ridge
        extension = None
    else:
        if engine == "baseline":
            sys.path.insert(0, baseline)
        from sklearn_rust import Ridge, _native
        path = Path(_native.__file__).resolve()
        if engine == "baseline" and not path.is_relative_to(baseline):
            raise ValueError("failed to load baseline wheel")
        extension = sha256(path.read_bytes()).hexdigest()
    opts = dict(alpha=1.)
    if engine == "sklearn" and recipe != "calendar":
        opts.update(solver="lsqr", tol=1e-12)
    x, y, q = worker.unpack(sys.stdin.buffer, config)

    def train():
        design, transform = encode(x, recipe)
        return Ridge(**opts).fit(design, y), transform

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        fit, (model, transform) = measure(train, config["repeats"])
        predict, output = measure(lambda: model.predict(transform(q)), config["repeats"])
    if output.shape != (len(q),) or not np.all(np.isfinite(output)):
        raise ValueError("invalid predictions")
    record = dict(fit=fit, predict=predict, options=opts, extension_sha256=extension)
    sys.stdout.buffer.write(json.dumps(record, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(np.asarray(output, "<f8").tobytes())


def compare(case, args, out):
    payload, _ = worker.pack(case)
    shape = [*case.x.shape, len(case.q)]
    config = dict(shape=shape, targets=case.y.shape, nnz=[], repeats=args.repeats)
    frozen, = (r for r in map(json.loads, SCREEN.read_bytes().splitlines()[1:])
               if r["name"] == "bike" and r["model"] == "calendar")
    if frozen["source"] != case.source:
        raise ValueError("Bike Sharing source or split changed")
    selection = select(case.x, case.y)
    truth_digest = sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest()
    if truth_digest != frozen["truth_sha256"]:
        raise ValueError("Bike Sharing holdout changed")
    header = dict(cpu=cpu_name(), host=platform.platform(), threads=1, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                  shape=shape, source=case.source, sha256=sha256(payload).hexdigest(),
                  truth_sha256=truth_digest, runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  rounds=args.rounds, repeats=args.repeats, seed=609, selection=selection)
    print(json.dumps(header, allow_nan=False), file=out, flush=True)
    print("Training selection:", selection)
    # The lookup is an implementation control, never a fourth model choice.
    recipes = (*RECIPES, "lookup") if args.lookup else RECIPES
    expected, designs = {}, {}
    for name in recipes:
        x, transform = encode(case.x, name)
        q = transform(case.q)
        design = Case("bike", "ridge", "mae", x, case.y, q, case.truth, case.source)
        data, nnz = worker.pack(design)
        digest = sha256(data).hexdigest()
        if name == "calendar" and digest != frozen["sha256"]:
            raise ValueError("calendar features differ from the published baseline")
        designs[name] = dict(width=x.shape[1], nnz=nnz, sha256=digest)
        if name == "lookup":
            if designs[name] != designs["hourly"]:
                raise ValueError("lookup changed the hourly train or query matrix")
            expected[name] = expected["hourly"]
        else:
            expected[name] = reference(x, case.y, q)

    keys = [(name, engine) for name in recipes for engine in ENGINES]
    orders = engine_orders(keys, args.rounds, random.Random(609), True)
    trials, quality, extensions = [], {}, {}
    for order in orders:
        trial = {}
        for name, engine in order:
            params = dict(config, recipe=name, engine=engine)
            command = [sys.executable, __file__, "--worker", json.dumps(params)]
            if engine == "baseline":
                command.append(str(args.baseline.resolve()))
            result = subprocess.check_output(command, input=payload, timeout=90)
            stats, values = result.split(b"\n", 1)
            row = json.loads(stats)
            extension = row["extension_sha256"]
            if extensions.setdefault(engine, extension) != extension:
                raise ValueError("worker extension changed between trials")
            pred = np.frombuffer(values, "<f8")
            key = f"{name}/{engine}"
            # Historical sparse LSQR misses the 1e-7 check. Retain those
            # misses as evidence, without weakening the current solver gate.
            historical = engine == "baseline" and name != "calendar"
            limit = 1e-6 if historical else (1e-8 if engine == "rust" else 1e-7)
            np.testing.assert_allclose(pred, expected[name], atol=limit, rtol=0, err_msg=key)
            delta = np.abs(pred - expected[name])
            score = dict(mae=float(np.mean(abs(pred - case.truth))), sha256=sha256(values).hexdigest(),
                         max_abs_error=float(delta.max()), above_1e_minus_7=int((delta > 1e-7).sum()))
            if quality.setdefault(key, score) != score:
                raise ValueError(f"{key} predictions changed between rounds")
            trial[key] = row
        if extensions["baseline"] == extensions["rust"]:
            raise ValueError("both Rust workers loaded the same wheel")
        if args.lookup and any(quality[f"lookup/{e}"] != quality[f"hourly/{e}"] for e in ENGINES):
            raise ValueError("lookup changed at least one prediction")
        trials.append(trial)
    print(json.dumps(dict(designs=designs, quality=quality, trials=trials), allow_nan=False), file=out)
    for name, engine in keys:
        key = f"{name}/{engine}"
        times = [median(t[key][p]["median_ms"] for t in trials) for p in ("fit", "predict")]
        peak = max(t[key][p]["peak_mib"] for t in trials for p in ("fit", "predict"))
        print(key, f"MAE {quality[key]['mae']:.6f}  {times[0]:.3f} / {times[1]:.3f} ms  {peak:.1f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--old-revision", required=True)
    parser.add_argument("--new-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lookup", action="store_true", help="also time the equivalent hourly CSR lookup")
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.repeats < 1:
        parser.error("use an even number of rounds >= 4 and positive repeats")
    with args.output.open("x") as out, threadpool_limits(limits=1):
        compare(Case("bike", "ridge", "mae", *prepared.load(args.atlas, "bike")), args, out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(json.loads(sys.argv[2]), *sys.argv[3:])
    else:
        main()
