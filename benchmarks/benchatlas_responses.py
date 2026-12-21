"""Compare full prediction batches without a long fit between responses."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from io import BytesIO
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import sys
import time
import warnings

from benchatlas import cases, cpu_name, worker
from atlas.builds import wrapper_digest
import numpy as np
from threadpoolctl import threadpool_limits


def serve(pipe, engine, baseline, row, payload):
    """Fit once in a dedicated interpreter, then wait for each turn."""
    if engine == "sklearn":
        import sklearn
        from sklearn import ensemble, linear_model
        api = linear_model if row["model"] in ("linear", "ridge_class") else ensemble
        identity = {"sklearn": sklearn.__version__}
    else:
        if engine == "baseline":
            sys.path.insert(0, str(baseline))
        import sklearn_rust as api
        lib = Path(api._native.__file__).resolve()
        if engine == "baseline" and not lib.is_relative_to(baseline):
            raise ValueError("wrong baseline")
        identity = dict(extension_sha256=sha256(lib.read_bytes()).hexdigest(),
                        wrapper_sha256=wrapper_digest(api, check_bytecode=True))
    x, y, q = worker.unpack(BytesIO(payload), dict(row, targets=row["target_shape"]))
    del payload
    options = row["sklearn_options"] if engine == "sklearn" else row["options"]
    regression = row["estimator"].endswith("Regressor")
    model = getattr(api, row["estimator"])(**options).fit(x, y if regression else y.astype(np.int64))
    if not regression:
        np.testing.assert_array_equal(model.classes_, np.unique(y))
    if regression or row["estimator"] == "RidgeClassifier":
        predict, shape = model.predict, (len(q), *y.shape[1:])
    else:
        predict, shape = model.predict_proba, (len(q), len(model.classes_))
    del x, y
    expected = row["quality"][engine]["sha256"]

    def check(output):
        # Multiclass outputs can be Fortran-contiguous. The original worker
        # serialized in row order, independent of the result's strides.
        values = np.ascontiguousarray(output, dtype="<f8")
        if values.shape != shape or sha256(values).hexdigest() != expected:
            raise ValueError(f"{engine} returned different predictions")

    check(predict(q))
    pipe.send(identity)
    while repeats := pipe.recv():
        check(predict(q))  # Warm up again after a different engine's turn.
        elapsed, cpu = [], []
        for _ in range(repeats):
            start_cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            output = predict(q)
            end = time.perf_counter_ns()
            cpu.append(time.process_time_ns() - start_cpu)
            elapsed.append(end - start)
            check(output)
            del output
        pipe.send(dict(elapsed_ns=elapsed, cpu_ns=cpu))


def run(pipe, *args):
    with pipe, warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error")
        serve(pipe, *args)


def receive(pipe):
    if not pipe.poll(180):
        raise TimeoutError("response worker timed out")
    return pipe.recv()


@contextmanager
def resident(engine, baseline, row, payload, header):
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=run, args=(child, engine, baseline, row, payload))
    process.start()
    child.close()
    try:
        identity = receive(parent)
        for trial in row["trials"]:
            ref = header if engine == "sklearn" else trial[engine]
            if any(ref[k] != v for k, v in identity.items()):
                raise ValueError("different installation from the paired study")
        yield parent
        parent.send(0)
        process.join(15)
        if process.exitcode != 0:
            raise RuntimeError("response worker failed to exit cleanly")
    finally:
        parent.close()
        process.join(2)
        if process.is_alive():
            process.terminate()
            process.join(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.study.read_bytes()
    header, *cases_in_study = map(json.loads, raw.splitlines())
    if (header["cpu"], header["python"], header["numpy"], header["threads"]) != (
            cpu_name(), platform.python_version(), np.__version__, 1):
        parser.error("expected the study's host, versions and thread budget")
    if not header.get("check_bytecode") or header["rounds"] < 4 or header["rounds"] % 2 or args.repeats < 1:
        parser.error("expected balanced paired rounds, checked caches and positive repeats")
    metadata = dict(study_sha256=sha256(raw).hexdigest(), repeats=args.repeats, warmup_per_turn=1,
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as out:
        print(json.dumps(metadata), file=out)
        for name in args.datasets:
            row, = (r for r in cases_in_study if r["name"] == name)
            if row["nnz"] or row["estimator"] not in (
                "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
                "ExtraTreesClassifier", "ExtraTreesRegressor", "LogisticRegression", "RidgeClassifier",
            ):
                raise ValueError("expected one supported dense estimator per dataset")
            case, = cases(args.atlas, name, [row["model"]])
            payload, _ = worker.pack(case)
            if sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("changed dataset or split")
            trials = []
            with ExitStack() as stack:
                workers = {e: stack.enter_context(resident(e, args.baseline.resolve(), row, payload, header))
                           for e in ("baseline", "rust", "sklearn")}
                for i, order in enumerate(row["trials"]):
                    if set(order) != workers.keys() or (i % 2 and list(order) != list(reversed(trials[-1]))):
                        raise ValueError("expected three engines and reversed pairs")
                    trial = {}
                    for engine in order:
                        workers[engine].send(args.repeats)
                        trial[engine] = receive(workers[engine])
                    trials.append(trial)
            print(json.dumps(dict(name=name, trials=trials)), file=out, flush=True)


if __name__ == "__main__":
    main()
