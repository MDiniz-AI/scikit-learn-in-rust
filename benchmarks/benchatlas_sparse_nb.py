"""Measure sparse MultinomialNB with the pinned BenchAtlas runner on PYTHONPATH."""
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

from benchatlas import __file__ as atlas_runner, cases, cpu_name, engine_orders, quality, worker
from atlas.case import Case
from workload_curve import measure
import numpy as np
import scipy
from scipy.sparse import csr_matrix, vstack
import sklearn
from threadpoolctl import threadpool_limits


def synthetic(classes, width, stored):
    rng = np.random.default_rng(591)

    def documents(rows, terms):
        # Partition the vocabulary so indices are unique within each document.
        group = width // terms
        j = np.arange(terms) * group + rng.integers(group, size=(rows, terms))
        values = rng.uniform(.25, 2., size=j.size)
        offsets = np.arange(0, j.size + 1, terms)
        return csr_matrix((values, j.ravel(), offsets), shape=(rows, width))

    x = documents(2_000, 32)
    q = vstack([csr_matrix((1, width)), documents(4_095, stored)], format="csr")
    y = 7 + 3 * (np.arange(x.shape[0]) % classes)
    truth = 7 + 3 * rng.integers(classes, size=q.shape[0])
    source = dict(revision="synthetic seed 591", split="separately generated train and query")
    return Case("synthetic", "nb", "accuracy", x, y, q, truth, source,
                tag=f"{classes} classes, {width} terms, {stored} stored per nonempty query", seed=591)


def run(engine, settings, baseline):
    if engine == "sklearn":
        from sklearn.naive_bayes import MultinomialNB
        extension = None
    else:
        if engine == "baseline":
            sys.path.insert(0, baseline)
        import sklearn_rust as rust
        MultinomialNB = rust.MultinomialNB
        extension = Path(rust._native.__file__).resolve()
        if engine == "baseline" and not extension.is_relative_to(baseline):
            raise ValueError("worker did not load the baseline extension")
    x, y, q = worker.unpack(sys.stdin.buffer, settings)
    y = y.astype(np.int64)
    repeats = settings["repeats"]
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        fit, model = measure(lambda: MultinomialNB(alpha=.1).fit(x, y), repeats)
        predict, out = measure(lambda: model.predict_proba(q), repeats)
        profile = {}
        if extension is not None:
            # Input construction includes canonicalization, copies and CSR checks.
            # Native prediction still checks the nonnegative count domain.
            profile["csr"], prepared = measure(lambda: model._input(q), repeats)
            profile["native"], native = measure(
                lambda: model._fitted().probabilities(prepared, False), repeats)
            np.testing.assert_array_equal(native, out)
        np.testing.assert_array_equal(model.classes_, np.unique(y))
        if out.shape != (q.shape[0], len(model.classes_)) or not np.isfinite(out).all():
            raise ValueError("invalid probability matrix")
        np.testing.assert_allclose(out.sum(axis=1), 1., rtol=0, atol=1e-12)
        np.testing.assert_allclose(model.predict_proba(q[:16].toarray()), out[:16],
                                   rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(model.predict(q), model.classes_[out.argmax(axis=1)])
        # A nonempty count tie and an empty row both choose the first sorted class.
        tie = MultinomialNB(alpha=.1).fit([[1., 2.], [1., 2.]], [41, 7])
        tied = csr_matrix([[2., 1.], [0., 0.]])
        np.testing.assert_allclose(tie.predict_proba(tied), .5, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(tie.predict(tied), [7, 7])
    result = dict(fit=fit, predict=predict, profile=profile, output_shape=out.shape,
                  warnings=[str(w.message).splitlines()[0] for w in caught])
    if extension is not None:
        result["extension_sha256"] = sha256(extension.read_bytes()).hexdigest()
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(np.asarray(out, dtype="<f8").tobytes())


def compare(case, args, rng):
    payload, nnz = worker.pack(case)
    shape = [*case.x.shape, case.q.shape[0]]
    config = dict(shape=shape, nnz=nnz, targets=case.y.shape, repeats=args.repeats)
    trials, controls, scores = [], [], {}
    max_gap, disagreement = 0., 0
    for order in engine_orders(["baseline", "rust", "sklearn", "control"], args.rounds, rng, True):
        trial, predictions = {}, {}
        for engine in order:
            command = [sys.executable, __file__, "--worker", engine, json.dumps(config),
                       str(args.baseline.resolve())]
            data = subprocess.check_output(command, input=payload, timeout=180)
            header, encoded = data.split(b"\n", 1)
            run_result = json.loads(header)
            if run_result["warnings"]:
                raise ValueError(f"{case.name}: {engine} warned: {run_result['warnings']}")
            out = np.frombuffer(encoded, "<f8").reshape(run_result.pop("output_shape"))
            predictions[engine] = out
            score = dict(quality(case, out), sha256=sha256(encoded).hexdigest())
            if scores.setdefault(engine, score) != score:
                raise ValueError(f"{case.name}: {engine} output changed across rounds")
            trial[engine] = run_result
        old, new, same = (trial[e]["extension_sha256"] for e in ("baseline", "rust", "control"))
        if new == old or new != same:
            raise ValueError("expected two distinct Rust builds and one same-build control")
        if trials and any(trial[e]["extension_sha256"] != trials[0][e]["extension_sha256"]
                          for e in ("baseline", "rust")):
            raise ValueError("Rust extension changed across rounds")
        if scores["baseline"] != scores["rust"] or scores["rust"] != scores["control"]:
            raise ValueError(f"{case.name}: Rust predictions changed")
        actual, reference = predictions["rust"], predictions["sklearn"]
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-12)
        max_gap = max(max_gap, float(np.max(np.abs(actual - reference))))
        disagreement = int(np.count_nonzero(actual.argmax(axis=1) != reference.argmax(axis=1)))
        controls.append(dict(position=order.index("control"), **trial.pop("control")))
        trials.append(trial)
    times = [median(t[e]["predict"]["median_ms"] for t in trials)
             for e in ("baseline", "rust", "sklearn")]
    print(case.name, case.tag, "response ms:", " / ".join(f"{v:.3f}" for v in times), flush=True)
    return dict(name=case.name, tag=case.tag, model=case.model, estimator="MultinomialNB",
                options=dict(alpha=.1), metric=case.metric, source=case.source, seed=case.seed,
                shape=shape, nnz=nnz, sha256=sha256(payload).hexdigest(),
                truth_sha256=sha256(np.asarray(case.truth, "<f8").tobytes()).hexdigest(),
                quality={e: s for e, s in scores.items() if e != "control"},
                max_output_gap=max_gap, reference_label_disagreement=disagreement,
                trials=trials, same_build_control=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, help="include local News and IMDb holdouts")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1 or args.rounds < 4 or args.rounds % 2:
        parser.error("use positive repeats and an even number of rounds >= 4")
    if not (args.baseline / "sklearn_rust/__init__.py").is_file():
        parser.error("--baseline must contain an installed sklearn_rust")
    atlas = Path(atlas_runner)
    files = [Path(__file__), atlas, atlas.with_name("workload_curve.py"),
             *sorted(atlas.with_name("atlas").glob("*.py"))]
    host = dict(cpu=cpu_name(), host=platform.platform(), threads=1, seed=591,
                python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, scipy=scipy.__version__, rounds=args.rounds,
                repeats=args.repeats, runner_sha256=sha256(b"".join(p.read_bytes() for p in files)).hexdigest())
    rng = random.Random(591)
    with args.output.open("x") as stream:
        print(json.dumps(host), file=stream, flush=True)
        for cfg in ((2, 4_096, 32), (20, 4_096, 32), (20, 39_424, 32), (20, 39_424, 128)):
            print(json.dumps(compare(synthetic(*cfg), args, rng), allow_nan=False),
                  file=stream, flush=True)
        if args.atlas:
            for dataset in ("news", "imdb"):
                for case in cases(args.atlas, dataset, None):
                    print(json.dumps(compare(case, args, rng), allow_nan=False),
                          file=stream, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4])
    else:
        main()
