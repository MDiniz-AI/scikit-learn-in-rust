"""Select a smaller California Housing forest on training folds and replay the frozen holdout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time
import warnings

from workload_curve import cpu_name, engine_orders, measure
from atlas import prepared, worker
from benchatlas_report import ENGINES, summary

import numpy as np
import psutil
import scipy
import sklearn
from threadpoolctl import threadpool_limits


SCREEN = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v2/screen.jsonl"
SCALES = {"ratios": (), "regional": (5, 25), "local": (5, 25, 50)}
CONTROL = dict(n_estimators=32, max_depth=16, random_state=42)
SMALL = dict(CONTROL, n_estimators=16, min_samples_leaf=2)


def folds(n, seed):
    parts = np.array_split(np.random.default_rng(seed).permutation(n), 5)
    for i, test in enumerate(parts):
        yield np.concatenate(parts[:i] + parts[i + 1:]), test


def corners(x, scale):
    """Four surrounding grid points, with bilinear weights. Fixed California bounds."""
    coord = (x[:, :2] - [-125., 32.]) * scale
    side = 12 * scale + 1
    if not np.all((coord >= 0) & (coord < side - 1)):
        raise ValueError("expected California longitude and latitude")
    lower = coord.astype(np.int32)
    lon, lat = (coord - lower).T
    ids = lower[:, 0] + side * lower[:, 1]
    weights = np.array([(1 - lon) * (1 - lat), lon * (1 - lat), (1 - lon) * lat, lon * lat])
    return ids + np.array([0, 1, side, side + 1])[:, None], weights, side ** 2


def neighborhood(x, y, scales):
    # Remove the income trend before pooling nearby prices. Every coefficient
    # and grid point is estimated only from the rows passed to this fit.
    income = x[:, 7]
    centered = income - income.mean()
    slope = (centered @ (y - y.mean())) / (centered @ centered) if np.ptp(income) else 0.
    intercept = y.mean() - slope * income.mean()
    residual = y - (intercept + slope * income)
    grids = []
    for scale in scales:
        ids, weights, size = corners(x, scale)
        mass = np.bincount(ids.ravel(), weights.ravel(), minlength=size)
        total = np.bincount(ids.ravel(), (weights * residual).ravel(), minlength=size)
        grids.append((scale, mass, total))

    def features(q):
        prior = np.zeros(len(q))
        prices = []
        for scale, mass, total in grids:
            ids, weights, _ = corners(q, scale)
            support = (weights * mass[ids]).sum(axis=0)
            # One pseudo-observation from the coarser scale. Empty cells
            # inherit that scale, falling back to the fitted trend.
            prior = ((weights * total[ids]).sum(axis=0) + prior) / (support + 1.)
            prices.append(intercept + slope * q[:, 7] + prior)
        return np.column_stack([*prices, support])

    return features


def design(x, y, recipe):
    if recipe == "original":
        return x, lambda rows: rows

    def ratios(rows):
        lon, lat, age, rooms, _, people, households, income = rows[:, :8].T
        if np.any(households <= 0):
            raise ValueError("expected positive household counts")
        return np.column_stack((lon, lat, age, rooms / households, people / households,
                                households, income))

    scales = SCALES[recipe]
    if not scales:
        return ratios(x), ratios
    # Inner cross-fitting is separate from the outer recipe comparison.
    context = np.empty((len(x), len(scales) + 1))
    for fit, held in folds(len(x), 42):
        context[held] = neighborhood(x[fit], y[fit], scales)(x[held])
    transform = neighborhood(x, y, scales)
    return np.column_stack((ratios(x), context)), lambda q: np.column_stack((ratios(q), transform(q)))


def check_cross_fit(x, y):
    """Changing an entire inner fold's labels cannot change its own design."""
    rows, targets = x[:100], y[:100]
    _, held = next(folds(len(rows), 42))
    changed = targets.copy()
    changed[held] += 1e6
    a, transform = design(rows, targets, "local")
    b, _ = design(rows, changed, "local")
    np.testing.assert_array_equal(a[held], b[held])
    np.testing.assert_array_equal(transform(rows[held]), transform(rows)[held])
    if np.array_equal(a, b):
        raise ValueError("the neighborhood features ignored every changed price")


def rmse(actual, prediction):
    return float(np.sqrt(np.mean((prediction - actual) ** 2)))


def select(x, y):
    from sklearn_rust import ExtraTreesRegressor
    scores = []
    for fit, held in folds(len(x), 615):
        errors = {}
        for recipe in SCALES:
            train, transform = design(x[fit], y[fit], recipe)
            model = ExtraTreesRegressor(**SMALL).fit(train, y[fit])
            errors[recipe] = rmse(y[held], model.predict(transform(x[held])))
        scores.append(dict(validation_rows=len(held), ids_sha256=sha256(held.astype("<i8")).hexdigest(),
                           rmse=errors))
    means = {name: float(np.mean([f["rmse"][name] for f in scores])) for name in SCALES}
    return dict(folds=scores, mean_rmse=means, selected=min(means, key=means.get))


def timed(fn, repeats):
    """Record all worker threads' CPU time next to each elapsed time."""
    cpu = []

    def call():
        start = time.process_time_ns()
        result = fn()
        cpu.append((time.process_time_ns() - start) / 1e6)
        return result

    stats, result = measure(call, repeats)
    # The first invocation includes the RSS sampler and is a warm-up.
    stats.update(cpu_trials_ms=cpu[1:], cpu_median_ms=median(cpu[1:]))
    return stats, result


def run(config, baseline=None):
    if config["engine"] == "sklearn":
        from sklearn.ensemble import ExtraTreesRegressor
        extension = None
    else:
        if baseline:
            sys.path.insert(0, baseline)
        from sklearn_rust import ExtraTreesRegressor, _native
        path = Path(_native.__file__).resolve()
        if baseline and not path.is_relative_to(baseline):
            raise ValueError("wrong baseline wheel")
        extension = sha256(path.read_bytes()).hexdigest()
    x, y, q = worker.unpack(sys.stdin.buffer, config)

    def train():
        features, transform = design(x, y, config["recipe"])
        return ExtraTreesRegressor(**config["options"]).fit(features, y), transform

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        fit, (model, transform) = timed(train, config["repeats"])
        predict, out = timed(lambda: model.predict(transform(q)), config["repeats"])
        # Outside both clocks, regenerate the matrices and replay the fitted estimator.
        a, encode = design(x, y, config["recipe"])
        b = encode(q)
        np.testing.assert_array_equal(out, model.predict(b))
        digest = sha256(a.astype("<f8", copy=False).tobytes() + b.astype("<f8", copy=False).tobytes())
    if out.shape != (len(q),) or not np.isfinite(out).all():
        raise ValueError("invalid predictions")
    record = dict(fit=fit, predict=predict, extension_sha256=extension, warnings=[],
                  design_sha256=digest.hexdigest(), width=a.shape[1])
    sys.stdout.buffer.write(json.dumps(record, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(out.astype("<f8", copy=False).tobytes())


def compare(args):
    from sklearn_rust import _native
    case, = prepared.cases(args.atlas, "housing", ["extra"])
    frozen, = (r for r in map(json.loads, SCREEN.read_bytes().splitlines()[1:])
               if r["name"] == "housing" and r["model"] == "extra")
    payload, _ = worker.pack(case)
    if (case.source != frozen["source"] or frozen["options"] != CONTROL
            or sha256(payload).hexdigest() != frozen["sha256"]
            or sha256(case.truth.astype("<f8")).hexdigest() != frozen["truth_sha256"]):
        raise ValueError("changed Housing split, settings or preprocessing")
    check_cross_fit(case.x, case.y)
    selection = select(case.x, case.y)
    print("Training selection:", selection, flush=True)
    if args.select_only:
        return
    previous = {}
    if args.confirm:
        initial, *recorded = map(json.loads, args.confirm.read_bytes().splitlines())
        previous = {r["tag"]: r for r in recorded}
        if (initial["selection"] != selection or len(recorded) != 2
                or set(previous) != {"original", selection["selected"]}):
            raise ValueError("training selection differs from the first run")
    coordinates = set(map(tuple, case.x[:, :2]))
    seen = np.array([tuple(p) in coordinates for p in case.q[:, :2]])
    recipes = {"original": CONTROL, selection["selected"]: SMALL}
    scripts = [Path(__file__), Path(worker.__file__), Path(prepared.__file__),
               Path(__file__).with_name("workload_curve.py")]
    header = dict(cpu=cpu_name(), host=platform.platform(), threads=1, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  psutil=psutil.__version__, cpu_timer="process_time_ns",
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                  rounds=args.rounds, repeats=args.repeats, seed=615, selection=selection,
                  seen_coordinates=int(seen.sum()), unseen_coordinates=int((~seen).sum()),
                  runner_sha256=sha256(b"".join(p.read_bytes() for p in scripts)).hexdigest(),
                  screen_sha256=sha256(SCREEN.read_bytes()).hexdigest())
    if args.confirm:
        header["confirmation_of"] = sha256(args.confirm.read_bytes()).hexdigest()
    rows = {}
    for recipe, options in recipes.items():
        row = {k: frozen[k] for k in ("name", "model", "seed", "shape", "nnz", "metric", "sha256",
                                      "truth_sha256", "source", "estimator", "target_shape")}
        rows[recipe] = dict(row, tag=recipe, options=options, quality={}, trials=[])
    extensions = {"rust": sha256(Path(_native.__file__).read_bytes()).hexdigest()}
    keys = [(name, engine) for name in recipes for engine in ENGINES]
    for order in engine_orders(keys, args.rounds, random.Random(615), True):
        for row in rows.values():
            row["trials"].append({})
        for name, engine in order:
            row = rows[name]
            config = dict(engine=engine, recipe=name, options=recipes[name], shape=row["shape"],
                          nnz=[], targets=case.y.shape, repeats=args.repeats)
            cmd = [sys.executable, __file__, "--worker", json.dumps(config)]
            if engine == "baseline":
                cmd.append(str(args.baseline.resolve()))
            result = subprocess.check_output(cmd, input=payload, timeout=300)
            stats, values = result.split(b"\n", 1)
            trial = json.loads(stats)
            ext = trial["extension_sha256"]
            if extensions.setdefault(engine, ext) != ext:
                raise ValueError("worker changed builds")
            for key in ("design_sha256", "width"):
                if row.setdefault(key, trial[key]) != trial[key]:
                    raise ValueError("engines received different features")
            pred = np.frombuffer(values, "<f8")
            score = dict(score=rmse(case.truth, pred), sha256=sha256(values).hexdigest(),
                         seen_rmse=rmse(case.truth[seen], pred[seen]),
                         unseen_rmse=rmse(case.truth[~seen], pred[~seen]))
            if row["quality"].setdefault(engine, score) != score:
                raise ValueError("predictions changed between rounds")
            if name == "original" and score["sha256"] != frozen["quality"][engine]["sha256"]:
                raise ValueError("original predictions differ from the screen")
            if previous and (previous[name]["design_sha256"] != row["design_sha256"]
                             or previous[name]["quality"][engine] != score):
                raise ValueError("features or predictions differ from the first run")
            trial["order"] = order.index((name, engine))
            row["trials"][-1][engine] = trial
        if extensions["baseline"] == extensions["rust"]:
            raise ValueError("both workers used the same wheel")
        if any(r["quality"]["rust"] != r["quality"]["baseline"] for r in rows.values()):
            raise ValueError("Rust predictions changed")
    with args.output.open("x") as out:
        for record in [header, *rows.values()]:
            print(json.dumps(record, allow_nan=False), file=out)
    print(*summary(rows.values()), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--confirm", type=Path, help="require the same training choice, features and predictions")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--old-revision")
    parser.add_argument("--new-revision")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.repeats < 1:
        parser.error("use an even number of rounds >= 4 and positive repeats")
    if not args.select_only and not all([args.baseline, args.old_revision, args.new_revision, args.output]):
        parser.error("provide both wheel revisions, --baseline and --output")
    with threadpool_limits(limits=1):
        compare(args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(json.loads(sys.argv[2]), *sys.argv[3:])
    else:
        main()
