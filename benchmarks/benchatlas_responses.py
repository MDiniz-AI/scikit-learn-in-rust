"""Alternate full response batches or fresh fits in persistent workers."""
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


def serve(pipe, engine, baseline, row, payload, refit):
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
    ctor = getattr(api, row["estimator"])
    if not regression:
        y = y.astype(np.int64)
        classes = np.unique(y)
    probabilities = not regression and row["estimator"] != "RidgeClassifier"
    shape = (len(q), len(classes)) if probabilities else (len(q), *y.shape[1:])
    expected = row["quality"][engine]["sha256"]

    def train():
        return ctor(**options).fit(x, y)

    def check(output):
        # Multiclass outputs can be Fortran-contiguous. The original worker
        # serialized in row order, independent of the result's strides.
        values = np.ascontiguousarray(output, dtype="<f8")
        if values.shape != shape or sha256(values).hexdigest() != expected:
            raise ValueError(f"{engine} returned different predictions")

    def checked_predict(model):
        if not regression:
            np.testing.assert_array_equal(model.classes_, classes)
        if row["estimator"] == "LogisticRegression":
            if any(int(model.n_iter_[0]) != t[engine]["iterations"] for t in row["trials"]):
                raise ValueError(f"{engine} changed the number of iterations")
        predict = model.predict_proba if probabilities else model.predict
        check(predict(q))
        return predict

    # One warm-up fit per worker. On a refit turn time a new estimator
    # on resident inputs, never a warm start or the checks on its outputs.
    if refit:
        checked_predict(train())
        call, args, validate = train, (), checked_predict
    else:
        call, args, validate = checked_predict(train()), (q,), check
        del x, y
    pipe.send(identity)
    while repeats := pipe.recv():
        if not refit:
            check(call(q))  # Warm up again after a different engine's turn.
        elapsed, cpu = [], []
        for _ in range(repeats):
            start_cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            output = call(*args)
            end = time.perf_counter_ns()
            cpu.append(time.process_time_ns() - start_cpu)
            elapsed.append(end - start)
            validate(output)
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
def resident(engine, baseline, row, payload, header, refit):
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=run, args=(child, engine, baseline, row, payload, refit))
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repeats", type=int, default=9, help="responses per turn (default: 9)")
    mode.add_argument("--refit-passes", type=int, metavar="N",
                      help="instead time one new fit per turn, replaying the recorded orders N times")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.study.read_bytes()
    header, *cases_in_study = map(json.loads, raw.splitlines())
    if (header["cpu"], header["python"], header["numpy"], header["threads"]) != (
            cpu_name(), platform.python_version(), np.__version__, 1):
        parser.error("expected the study's host, versions and thread budget")
    if not header.get("check_bytecode") or header["rounds"] < 4 or header["rounds"] % 2 or args.repeats < 1:
        parser.error("expected balanced paired rounds, checked caches and positive repeats")
    refit = args.refit_passes is not None
    if refit and args.refit_passes < 1:
        parser.error("expected a positive number of passes")
    metadata = dict(study_sha256=sha256(raw).hexdigest(), repeats=args.repeats, warmup_per_turn=1,
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    if refit:
        metadata.update(phase="fit", passes=args.refit_passes, repeats=1,
                        warmup_per_turn=0, warmup_per_worker=1)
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
                workers = {e: stack.enter_context(resident(e, args.baseline.resolve(), row, payload, header, refit))
                           for e in ("baseline", "rust", "sklearn")}
                if len(row["trials"]) != header["rounds"]:
                    raise ValueError("incomplete trial sequence")
                for i, order in enumerate(row["trials"] * (args.refit_passes or 1)):
                    if set(order) != workers.keys() or (i % 2 and list(order) != list(reversed(trials[-1]))):
                        raise ValueError("expected three engines and reversed pairs")
                    trial = {}
                    for engine in order:
                        workers[engine].send(metadata["repeats"])
                        trial[engine] = receive(workers[engine])
                    trials.append(trial)
            print(json.dumps(dict(name=name, trials=trials)), file=out, flush=True)


if __name__ == "__main__":
    main()
