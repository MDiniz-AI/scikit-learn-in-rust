"""Time public binary probabilities, input conversion and prepacked scoring separately."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from benchatlas import cases
from atlas import worker
from workload_curve import cpu_name

import numpy as np
from scipy.special import expit
from sklearn_rust import LogisticRegression, _native
from sklearn_rust._base import _features
from threadpoolctl import threadpool_limits


def profile(case, frozen, repeats):
    payload, _ = worker.pack(case)
    if sha256(payload).hexdigest() != frozen["sha256"]:
        raise ValueError(f"changed inputs for {case.name}")
    del payload
    model = LogisticRegression(**frozen["options"]).fit(
        np.ascontiguousarray(case.x), case.y.astype(np.int64))
    coefficients = np.append(model.coef_, model.intercept_).astype("<f8", copy=False)
    coefficient_hash = sha256(coefficients.tobytes()).hexdigest()
    if int(model.n_iter_[0]) != frozen["trials"][0]["rust"]["iterations"]:
        raise ValueError(f"changed step count for {case.name}")
    native = model._fitted()
    query = np.ascontiguousarray(case.q)
    for count in (1, 32, len(query)):
        q = query[:count]
        owned = _features(q)
        calls = {
            "input": lambda: _features(model._checked_matrix(q, model.n_features_in_)),
            "native": lambda: native.scores(owned, "probability"),
            "public": lambda: model.predict_proba(q),
        }
        # Independent ordered dot products: one vector update per feature.
        margins = np.full(count, model.intercept_[0])
        for column, slope in zip(q.T, model.coef_[0], strict=True):
            margins += column * slope
        out = calls["public"]()
        np.testing.assert_array_equal(out, calls["native"]())
        np.testing.assert_array_equal(margins, model.decision_function(q))
        np.testing.assert_allclose(out[:, 1], expit(margins), rtol=2e-15, atol=1e-300)
        digest = sha256(out.astype("<f8", copy=False).tobytes()).hexdigest()
        if count == len(query) and digest != frozen["quality"]["rust"]["sha256"]:
            raise ValueError(f"changed predictions for {case.name}")
        samples = {key: [] for key in calls}
        for fn in calls.values():
            fn()
        for i in range(repeats):
            for key in (reversed(calls) if i % 2 else calls):
                fn = calls[key]
                start = time.perf_counter_ns()
                result = fn()
                samples[key].append((time.perf_counter_ns() - start) / 1e6)
                del result
        yield dict(dataset=case.name, query_shape=q.shape, coefficients_sha256=coefficient_hash,
                   output_sha256=digest, trials_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("use a positive even repeat count")
    screen = Path(__file__).resolve().parents[1] / "docs/research/benchatlas-v2/screen.jsonl"
    data = screen.read_bytes()
    frozen = {r["name"]: r for r in map(json.loads, data.splitlines()[1:]) if r["model"] == "linear"}
    header = dict(cpu=cpu_name(), threads=1, repeats=args.repeats,
                  extension_sha256=sha256(Path(_native.__file__).read_bytes()).hexdigest(),
                  screen_sha256=sha256(data).hexdigest(),
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as out, threadpool_limits(limits=1):
        print(json.dumps(header), file=out)
        for name in ("santander", "porto", "fraud"):
            case, = cases(args.atlas, name, ["linear"])
            for row in profile(case, frozen[name], args.repeats):
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
            del case


if __name__ == "__main__":
    main()
