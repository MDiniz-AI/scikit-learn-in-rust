"""Fixed Bike Sharing loss comparison and an uncalibrated 10–90% interval."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys

from workload_curve import cpu_name, engine_orders
from benchatlas import cases, settings, worker

import numpy as np
import scipy
import sklearn
from sklearn.metrics import mean_pinball_loss


HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / "docs/research/benchatlas-v3/screen.jsonl"
RECIPES = {
    "mean": {},
    "median": {"loss": "absolute_error"},
    "p10": {"loss": "quantile", "quantile": .1},
    "p90": {"loss": "quantile", "quantile": .9},
}


def runner_hash():
    paths = [Path(__file__), HERE / "benchatlas.py", HERE / "workload_curve.py",
             *sorted((HERE / "atlas").glob("*.py"))]
    return sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def scores(truth, pred, recipe):
    result = dict(mae=float(np.mean(abs(truth - pred))), sha256=sha256(pred).hexdigest())
    if "quantile" in recipe:
        q = recipe["quantile"]
        r = truth - pred
        result["pinball"] = float(np.mean(np.maximum(q * r, (q - 1) * r)))
        np.testing.assert_allclose(result["pinball"], mean_pinball_loss(truth, pred, alpha=q))
    return result


def interval(truth, lower, upper):
    # Independent fits can cross. Count them as misses and do not swap them.
    valid = lower <= upper
    return dict(crossings=int((~valid).sum()),
                covered=int(((truth >= lower) & (truth <= upper)).sum()),
                mean_width=float(np.mean((upper - lower)[valid])) if valid.any() else None)


def compare(args, out):
    case, = cases(args.atlas, "bike", ["hist"])
    data, nnz = worker.pack(case)
    module, model, method, options = settings(case, tol=1e-4)
    screen = SCREEN.read_bytes()
    frozen, = (r for r in map(json.loads, screen.splitlines()[1:])
               if r["name"] == case.name and r["model"] == case.model)
    identity = dict(shape=[*case.x.shape, len(case.q)], source=case.source, options=options,
                    sha256=sha256(data).hexdigest(), truth_sha256=sha256(case.truth.astype("<f8")).hexdigest())
    if any(frozen[k] != v for k, v in identity.items()):
        raise ValueError("Bike split, features, targets or tree settings changed since v3")
    digest = runner_hash()
    header = dict(**identity, cpu=cpu_name(), host=platform.platform(), threads=1,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, runner_sha256=digest, screen_sha256=sha256(screen).hexdigest(),
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                  rounds=args.rounds, repeats=args.repeats, seed=629, recipes=RECIPES)
    print(json.dumps(header, allow_nan=False), file=out, flush=True)
    # Only squared error was available in the previous Rust wheel.
    keys = [("mean", "baseline")] + [(r, e) for r in RECIPES for e in ("rust", "sklearn")]
    trials, outputs, quality, extensions = [], {}, {}, {}
    for order in engine_orders(keys, args.rounds, random.Random(629), True):
        trial = {}
        for recipe, engine in order:
            key = f"{recipe}/{engine}"
            config = dict(shape=identity["shape"], targets=case.y.shape, nnz=nnz, module=module,
                          estimator=model, method=method, repeats=args.repeats, options=options | RECIPES[recipe])
            command = [sys.executable, HERE / "benchatlas.py", "--worker", engine, json.dumps(config)]
            if engine == "baseline":
                command.append(args.baseline.resolve())
            response = subprocess.check_output(command, input=data, timeout=120)
            stats, values = response.split(b"\n", 1)
            trial[key] = record = json.loads(stats)
            extension = record.get("extension_sha256")
            if record["warnings"] or extensions.setdefault(engine, extension) != extension:
                raise ValueError(f"{key}: worker warning or extension change")
            pred = np.frombuffer(values, "<f8")
            if pred.shape != case.truth.shape or not np.isfinite(pred).all():
                raise ValueError(f"{key}: invalid predictions")
            score = scores(case.truth, pred, RECIPES[recipe])
            if recipe == "mean" and score["sha256"] != frozen["quality"][engine]["sha256"]:
                raise ValueError(f"{key}: v3 control changed")
            if quality.setdefault(key, score) != score:
                raise ValueError(f"{key}: predictions changed between rounds")
            outputs[key] = pred
        if extensions["baseline"] == extensions["rust"]:
            raise ValueError("both Rust workers loaded the same wheel")
        trials.append(trial)
    if runner_hash() != digest:
        raise ValueError("runner changed during the comparison")
    intervals = {e: interval(case.truth, outputs[f"p10/{e}"], outputs[f"p90/{e}"])
                 for e in ("rust", "sklearn")}
    gaps = {r: float(np.max(abs(outputs[f"{r}/rust"] - outputs[f"{r}/sklearn"]))) for r in RECIPES}
    print(json.dumps(dict(quality=quality, intervals=intervals, max_output_gap=gaps, trials=trials),
                     allow_nan=False), file=out)
    for recipe, engine in keys:
        key = f"{recipe}/{engine}"
        times = [median(t[key][p]["median_ms"] for t in trials) for p in ("fit", "predict")]
        peak = max(t[key][p]["peak_mib"] for t in trials for p in ("fit", "predict"))
        print(key, f"MAE {quality[key]['mae']:.6f}  {times[0]:.3f} / {times[1]:.3f} ms  {peak:.1f} MiB")
    print("Intervals:", intervals)
    print("Max absolute gaps:", gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--old-revision", required=True)
    parser.add_argument("--new-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.repeats < 1:
        parser.error("use an even number of rounds >= 4 and positive repeats")
    with args.output.open("x") as out:
        compare(args, out)
