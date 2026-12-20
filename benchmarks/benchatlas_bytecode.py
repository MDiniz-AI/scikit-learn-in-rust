"""Isolate the effect of compiling the installed Python wrapper on worker RSS."""
import argparse
import compileall
from hashlib import sha256
import json
from pathlib import Path
import platform
from py_compile import PycInvalidationMode
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from workload_curve import cpu_name, engine_orders
from benchatlas import cases, settings, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    case, = cases(args.root, "cancer", ["linear"])
    buffers, nnz = worker.pack(case)
    module, estimator, method, options = settings(case, 1e-4)
    config = dict(module=module, estimator=estimator, method=method, options=options,
                  shape=[*case.x.shape, len(case.q)], nnz=nnz, targets=case.y.shape, repeats=2)
    runner = Path(__file__).with_name("benchatlas.py")
    rng = random.Random(646)
    header = dict(cpu=cpu_name(), python=platform.python_version(), case=case.name, config=config,
                  sha256=sha256(buffers).hexdigest(), seed=646, rounds=6, threads=1)
    with args.output.open("x") as out, TemporaryDirectory(dir=args.output.resolve().parent) as temp:
        print(json.dumps(header), file=out, flush=True)
        for engine in ("baseline", "candidate"):
            for mode in ("warm", "cold"):
                dest = Path(temp, engine, mode, "sklearn_rust")
                shutil.copytree(getattr(args, engine) / "sklearn_rust", dest,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                if mode == "warm" and not compileall.compile_dir(
                        dest, quiet=1, invalidation_mode=PycInvalidationMode.CHECKED_HASH):
                    raise ValueError("could not precompile wrapper")
            trials = []
            identities = set()
            for order in engine_orders(["warm", "cold"], 6, rng, True):
                trial = {}
                for mode in order:
                    # Both conditions use the same import route. -B keeps the
                    # cold copy cold and still allows reading the warm cache.
                    path = Path(temp, engine, mode).resolve()
                    cmd = [sys.executable, "-B", runner, "--worker", "baseline", json.dumps(config), path]
                    data = subprocess.check_output(cmd, input=buffers, timeout=60)
                    stats, output = data.split(b"\n", 1)
                    run = json.loads(stats)
                    if run["warnings"]:
                        raise ValueError(run["warnings"])
                    identities.add((run.pop("extension_sha256"), run.pop("wrapper_sha256"),
                                    sha256(output).hexdigest(), run["iterations"]))
                    trial[mode] = run
                trials.append(trial)
            (extension, wrapper, result, steps), = identities
            print(json.dumps(dict(engine=engine, extension_sha256=extension, wrapper_sha256=wrapper,
                                  result_sha256=result, iterations=steps, trials=trials)), file=out, flush=True)


if __name__ == "__main__":
    main()
