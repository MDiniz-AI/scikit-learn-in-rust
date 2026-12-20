"""Exact SciFact retrieval: v3 stable sorts, partial selection and Rust postings."""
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
from benchatlas import cases, settings, worker

import numpy as np
import scipy
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / "docs/research/benchatlas-v3/screen.jsonl"
ENGINES = ("baseline", "sklearn", "partial", "rust")
K = 10


def runner_hash():
    paths = [Path(__file__), HERE / "benchatlas.py", HERE / "workload_curve.py",
             *sorted((HERE / "atlas").glob("*.py"))]
    return sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def partial(scores):
    """A cutoff, unlike a slice of argpartition indices, preserves ties at k."""
    ids = np.empty((len(scores), K), dtype=np.intp)
    for i, row in enumerate(scores):
        cutoff = np.partition(row, -K)[-K]
        better = np.flatnonzero(row > cutoff)
        tied = np.flatnonzero(row == cutoff)[:K - len(better)]
        ids[i, :len(better)] = better[np.argsort(-row[better], kind="stable")]
        ids[i, len(better):] = tied
    return ids


def run(engine, config, baseline):
    if engine in ("baseline", "sklearn"):
        return worker.run(engine, config, baseline)
    if engine == "partial":
        from sklearn.feature_extraction.text import TfidfTransformer
    elif engine == "rust":
        from sklearn_rust import TfidfTransformer, _native
    else:
        raise ValueError(engine)
    x, _, q = worker.unpack(sys.stdin.buffer, config)
    repeats = config["repeats"]

    def build():
        model = TfidfTransformer(**config["options"])
        if engine == "rust":
            return model.fit_index(x)
        # Pay for the CSR transpose at build time instead of every query.
        return model, model.fit_transform(x).T.tocsr()

    def retrieve():
        if engine == "rust":
            return index.top_k(q, K)
        model, docs = index
        scores = (model.transform(q) @ docs).toarray()
        ids = partial(scores)
        return np.take_along_axis(scores, ids, axis=1), ids

    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        fit, index = measure(build, repeats)
        predict, (scores, ids) = measure(retrieve, repeats)
    stats = dict(fit=fit, predict=predict, output_shape=ids.shape,
                 warnings=[str(w.message) for w in caught])
    if engine == "rust":
        stats["extension_sha256"] = sha256(Path(_native.__file__).read_bytes()).hexdigest()
    sys.stdout.buffer.write(json.dumps(stats, allow_nan=False).encode() + b"\n")
    sys.stdout.buffer.write(ids.astype("<f8").tobytes())
    sys.stdout.buffer.write(scores.astype("<f8").tobytes())


def compare(args, out):
    import sklearn
    from sklearn.feature_extraction.text import TfidfTransformer

    case, = cases(args.atlas, "beir", ["retrieve"])
    data, nnz = worker.pack(case)
    module, estimator, method, options = settings(case, tol=1e-4)
    screen = SCREEN.read_bytes()
    frozen, = (r for r in map(json.loads, screen.splitlines()[1:]) if r["name"] == case.name)
    identity = dict(shape=[*case.x.shape, case.q.shape[0]], nnz=nnz, source=case.source,
                    options=options, sha256=sha256(data).hexdigest(),
                    truth_sha256=sha256(case.truth.astype("<f8").tobytes()).hexdigest())
    if any(frozen[key] != value for key, value in identity.items()):
        raise ValueError("SciFact counts, labels, split or TF-IDF options changed since v3")
    config = dict(module=module, estimator=estimator, method=method, options=options,
                  targets=None, nnz=nnz, shape=identity["shape"], repeats=args.repeats)
    digest = runner_hash()
    header = dict(**identity, cpu=cpu_name(), host=platform.platform(), threads=1,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  sklearn=sklearn.__version__, runner_sha256=digest, screen_sha256=sha256(screen).hexdigest(),
                  baseline_revision=args.old_revision, candidate_revision=args.new_revision,
                  rounds=args.rounds, repeats=args.repeats, seed=632, k=K)
    print(json.dumps(header, allow_nan=False), file=out, flush=True)

    # This reference is outside the timed processes and their RSS samples.
    reference = TfidfTransformer(**options)
    docs = reference.fit_transform(case.x)
    products = (reference.transform(case.q) @ docs.T).toarray()
    expected = np.argsort(-products, kind="stable", axis=1)[:, :K]
    expected_scores = np.take_along_axis(products, expected, axis=1)
    quality = dict(**case.evaluate(expected), sha256=sha256(expected.astype("<f8").tobytes()).hexdigest())
    if any(q != quality for q in frozen["quality"].values()):
        raise ValueError("reference ranking or NDCG differs from v3")
    del products

    trials, extensions, checks = [], {}, {}
    for order in engine_orders(ENGINES, args.rounds, random.Random(632), True):
        trial = {}
        for engine in order:
            command = [sys.executable, __file__, "--worker", engine, json.dumps(config), args.baseline.resolve()]
            result = subprocess.check_output(command, input=data, timeout=120)
            stats, values = result.split(b"\n", 1)
            trial[engine] = record = json.loads(stats)
            if record["warnings"] or record["output_shape"] != list(expected.shape):
                raise ValueError(f"{engine}: warning or invalid output shape")
            if engine in ("baseline", "rust"):
                ext = record["extension_sha256"]
                if extensions.setdefault(engine, ext) != ext:
                    raise ValueError(f"{engine}: extension changed")
            arrays = np.frombuffer(values, "<f8").reshape(-1, *expected.shape)
            np.testing.assert_array_equal(arrays[0], expected)
            if engine in ("partial", "rust"):
                _, scores = arrays
                np.testing.assert_allclose(scores, expected_scores, rtol=1e-12, atol=1e-14)
                check = dict(sha256=sha256(scores).hexdigest(),
                             max_abs_gap=float(np.max(abs(scores - expected_scores))))
                if checks.setdefault(engine, check) != check:
                    raise ValueError(f"{engine}: score drift between rounds")
            elif len(arrays) != 1:
                raise ValueError("unexpected v3 output")
        if extensions["baseline"] == extensions["rust"]:
            raise ValueError("the two Rust workers loaded the same wheel")
        trials.append(trial)
    if digest != runner_hash():
        raise ValueError("runner changed during comparison")
    print(json.dumps(dict(quality=quality, scores=checks, trials=trials), allow_nan=False), file=out)
    print("NDCG@10:", quality["score"], "IDs checked per worker:", expected.size, "scores:", checks)
    for engine in ENGINES:
        times = [median(t[engine][p]["median_ms"] for t in trials) for p in ("fit", "predict")]
        peak = max(t[engine][p]["peak_mib"] for t in trials for p in ("fit", "predict"))
        print(f"{engine}: index {times[0]:.3f} ms, query {times[1]:.3f} ms, peak {peak:.1f} MiB")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        run(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4])
        sys.exit()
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
        parser.error("use even rounds >= 4 and positive repeats")
    with args.output.open("x") as out:
        compare(args, out)
