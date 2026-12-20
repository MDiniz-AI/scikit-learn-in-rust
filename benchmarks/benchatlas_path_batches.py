"""Check and time query prefixes of the paired IsolationForest recording."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import warnings

from benchatlas import cases, cpu_name, worker
from atlas.builds import wrapper_digest
import numpy as np
from threadpoolctl import threadpool_limits


SIZES = (1, 32, 127, 128, 256, 1024)
REPEATS = 15


def measure(engine, config, baseline=None):
    if engine == "sklearn":
        import sklearn
        from sklearn.ensemble import IsolationForest
        result = dict(sklearn=sklearn.__version__)
    else:
        if baseline:
            sys.path.insert(0, baseline)
        import sklearn_rust
        from sklearn_rust import IsolationForest
        lib = Path(sklearn_rust._native.__file__).resolve()
        if baseline and not lib.is_relative_to(baseline):
            raise ValueError("wrong baseline")
        result = dict(extension_sha256=sha256(lib.read_bytes()).hexdigest(),
                      wrapper_sha256=wrapper_digest(sklearn_rust, check_bytecode=True))
    x, _, q = worker.unpack(sys.stdin.buffer, config)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error")
        model = IsolationForest(**config["options"]).fit(x)
        full = model.score_samples(q)
        result["sha256"] = sha256(np.asarray(-full, "<f8")).hexdigest()
        result["trials_ns"] = {}
        for size in SIZES:
            batch = q[:size]
            expected = full[:size].tobytes()
            if model.score_samples(batch).tobytes() != expected:
                raise ValueError("prefix scores differ from full batch")
            times = []
            for _ in range(REPEATS):
                start = perf_counter_ns()
                scores = model.score_samples(batch)
                times.append(perf_counter_ns() - start)
                if scores.tobytes() != expected:
                    raise ValueError("timed scores changed")
                del scores
            result["trials_ns"][size] = times
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", type=Path, help="six-round full-batch comparison")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.study.read_bytes()
    header, *rows = map(json.loads, raw.splitlines())
    if (header["rounds"], header["cpu"], header["python"], header["numpy"]) != (
            6, cpu_name(), platform.python_version(), np.__version__):
        parser.error("expected the full study's host, versions and rounds")
    study = {(r["name"], r["tag"]): r for r in rows}
    if len(study) != 6 or len(rows) != 6:
        parser.error("expected six distinct splits")
    metadata = dict(study_sha256=sha256(raw).hexdigest(), repeats=REPEATS, sizes=SIZES,
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as out:
        print(json.dumps(metadata), file=out)
        for name in ("thyroid", "shuttle"):
            for case in cases(args.atlas, name, None):
                row = study.pop((name, case.tag))
                payload, nnz = worker.pack(case)
                shape = [*case.x.shape, len(case.q)]
                if (sha256(payload).hexdigest() != row["sha256"] or shape != row["shape"]
                        or len(case.q) < max(SIZES)):
                    raise ValueError("changed inputs")
                config = dict(options=row["options"], shape=shape, nnz=nnz, targets=None)
                trials = []
                for order in row["trials"]:
                    trial = {}
                    for engine, previous in order.items():
                        command = [sys.executable, "-B", __file__, "--worker", engine, json.dumps(config)]
                        if engine == "baseline":
                            command.append(args.baseline.resolve())
                        result = json.loads(subprocess.check_output(command, input=payload, timeout=120))
                        if result.pop("sha256") != row["quality"][engine]["sha256"]:
                            raise ValueError("full scores changed")
                        trial[engine] = result.pop("trials_ns")
                        reference = header if engine == "sklearn" else previous
                        if any(reference[k] != v for k, v in result.items()):
                            raise ValueError("changed installation")
                    trials.append(trial)
                print(json.dumps(dict(name=name, tag=case.tag, trials=trials)), file=out, flush=True)
        if study:
            raise ValueError("incomplete study")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(measure(sys.argv[2], json.loads(sys.argv[3]), *sys.argv[4:])))
    else:
        main()
