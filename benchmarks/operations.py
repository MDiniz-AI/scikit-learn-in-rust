"""Record small, direct checks of the Rust bindings against the pinned Python models.

Run from the repository root. The output includes the actual inputs and both
response vectors, so a reviewer can audit the reported max absolute differences.
"""
import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "benchmarks/requirements.txt"
RIDGE = ROOT / "benchmarks/fixtures/ridge-classifier.json"


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args], cwd=ROOT, text=True).strip()


def load_bindings():
    """Use the build from this checkout, even if another wheel is installed."""
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "sklearn-rust-python"],
                   cwd=ROOT, env={**os.environ, "PYO3_PYTHON": sys.executable}, check=True)
    target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target")
    library = target / "release" / {"darwin": "lib_native.dylib", "win32": "_native.dll"}.get(
        sys.platform, "lib_native.so")
    name = "sklearn_rust._native"
    loader = importlib.machinery.ExtensionFileLoader(name, str(library.resolve()))
    spec = importlib.util.spec_from_loader(name, loader)
    native = importlib.util.module_from_spec(spec)
    sys.modules[name] = native
    loader.exec_module(native)
    sys.path.insert(0, str(ROOT / "python"))
    return importlib.import_module("sklearn_rust")


def array(x):
    # JSON null is a missing numeric value, never an implicit sparse zero.
    return np.asarray(x, dtype=float)


def responses(api, name, data):
    x, q = data["x"], data.get("query")
    options = data.get("options", {})
    if name == "TfidfVectorizer":
        model = api(name, sparse_output=True) if api.rust else api(name)
        model.fit(x)
        result = model.transform(q)
        return [model.get_feature_names_out(), model.idf_, result.toarray()]
    x = array(x)
    q = array(q) if q is not None else None
    if data.get("csr"):
        x, q = csr_matrix(x), csr_matrix(q)
    if name == "tabular":
        model = api("Pipeline", steps=[
            ("fill", api("SimpleImputer", strategy="median")),
            ("encode", api("OneHotEncoder", handle_unknown="ignore")),
            ("predict", api("LogisticRegression", tol=1e-10, max_iter=500)),
        ]).fit(x, data["y"])
        return [model.classes_, model.predict(q), model.predict_proba(q)]
    model = api(name, **options)
    if name in ("SimpleImputer", "OneHotEncoder"):
        result = model.fit(x).transform(q)
        return [result.toarray() if hasattr(result, "toarray") else result]
    if name == "TruncatedSVD":
        model.fit(x)
        # Removing the arbitrary sign also handles a rotated basis of the same subspace.
        z = model.transform(q)
        return [model.singular_values_, z @ z.T]
    if name == "TargetEncoder":
        train = model.fit_transform(x, array(data["y"]))
        return [train, model.transform(q)]
    if name == "MiniBatchKMeans":
        model.partial_fit(x)
        if "next" in data:
            model.partial_fit(csr_matrix(data["next"], dtype=float), sample_weight=data["weights"])
        return [model.predict(q), model.cluster_centers_]
    model.fit(x, np.asarray(data["y"]), sample_weight=data.get("weights"))
    if name == "RidgeCV":
        return [model.alpha_, model.predict(q), model.cv_results_]
    if name == "RidgeClassifier":
        return [model.classes_, model.predict(q), model.decision_function(q)]
    return [model.classes_, model.predict(q), model.predict_proba(q)]


MODULES = {
    "RidgeClassifier": "linear_model", "RidgeCV": "linear_model",
    "SimpleImputer": "impute", "OneHotEncoder": "preprocessing",
    "LogisticRegression": "linear_model", "TfidfVectorizer": "feature_extraction",
    "TruncatedSVD": "decomposition", "RandomForestClassifier": "ensemble",
    "TargetEncoder": "preprocessing", "MiniBatchKMeans": "cluster",
    "Pipeline": "pipeline",
}


class API:
    def __init__(self, rust=None):
        self.rust = rust

    def __call__(self, name, **options):
        module = "feature_extraction.text" if name == "TfidfVectorizer" else MODULES[name]
        source = self.rust or importlib.import_module(f"sklearn.{module}")
        return getattr(source, name)(**options)


def cases():
    x = [[-2, 0], [-1, 1], [-1, 0], [1, 1], [2, 0], [3, 1]]
    y = [3, 3, 3, 41, 41, 41]
    query = [[-2, 0], [1, 1], [2, 1]]
    xy = dict(x=x, y=y, query=query)
    ridge = json.loads(RIDGE.read_text())
    ridge["options"] = {"alpha": ridge.pop("alpha")}
    margins = "fit → classes, predict, decision_function"
    yield "RidgeClassifier", margins, 1e-10, xy, ridge, {**xy, "weights": [1, 2]}
    missing = [[None, 0], [2, 1], [1, 1], [0, None], [0, 0], [3, 1]]
    fill = dict(x=missing, query=[[None, 1], [0, None]], options={"strategy": "median"})
    yield "SimpleImputer", "fit → transform", 1e-14, fill, {
        **fill, "x": [[None, None], [0, None], [2, None]],
        "options": {"keep_empty_features": True}}, {**fill, "query": [[1]]}
    encoded = dict(x=x, query=query)
    unseen = dict(x=x, query=[[99, 0], [2, 5]], options={"handle_unknown": "ignore"})
    yield "OneHotEncoder", "fit → transform (CSR output)", 0, encoded, unseen, {
        **unseen, "options": {"handle_unknown": "error"}}
    logistic = dict(**xy, options=dict(tol=1e-10, max_iter=500))
    predict = "fit → classes, predict, predict_proba"
    yield "LogisticRegression", predict, 1e-6, logistic, {
        **logistic, "csr": True, "weights": [1, 0, 1, 2, 3, 1]}, {**logistic, "y": [3] * 6}
    text = dict(x=["red sky", "blue sky", "red rain", "rain"], query=["blue sky", "red"])
    yield "TfidfVectorizer", "fit → vocabulary, IDF, transform", 1e-12, text, {
        **text, "query": ["rain rain sky", "", "unknown"]}, {**text, "x": ["", "a"]}
    svd = dict(x=[[1, 0, 3], [0, 1, 0], [2, 0, 1], [0, 2, 4]],
               query=[[1, 1, 0], [2, 1, 1]], options=dict(n_components=2, random_state=42))
    yield "TruncatedSVD", "fit → singular values, transformed Gram matrix", 1e-9, svd, {
        **svd, "csr": True}, {**svd, "options": {"n_components": 4}}
    forest = dict(**xy, options=dict(bootstrap=False, n_estimators=5, max_features=1.0,
                                     random_state=42))
    yield "RandomForestClassifier", predict, 1e-12, forest, {
        **forest, "x": [[-2, 0], [None, 1], [-1, 0], [1, 1], [2, 0], [3, 1]],
        "query": [[None, 0], [2, 1]]}, {**forest, "y": y[:-1]}
    cv = dict(x=x, y=[1., 4., 2., 3., 7., 8.], query=query, options=dict(store_cv_results=True))
    yield "RidgeCV", "leave-one-out → alpha, predict, deleted losses", 1e-9, cv, {
        **cv, "weights": [1, 2, 1, 0.5, 2, 1]}, {**cv, "options": {"alphas": [0.]}}
    target = dict(x=[[1], [2], [1], [2], [1], [2]], y=cv["y"], query=[[1], [2]],
                  options=dict(cv=3, smooth=0., shuffle=False, target_type="continuous"))
    yield "TargetEncoder", "cross-fit training rows → transform", 1e-12, target, {
        **target, "x": [[1], [1], [2], [2], [3], [3]], "query": [[4], [2]]}, {
        **target, "y": [1., 2.]}
    batches = dict(x=x, query=query, options=dict(n_clusters=2, init=[[-2., 0.], [2., 0.]],
                                                n_init=1, random_state=42, reassignment_ratio=0.))
    yield "MiniBatchKMeans", "partial_fit → predict, centers", 1e-12, batches, {
        **batches, "csr": True, "next": [[0, 0], [-3, 1], [3, 2]], "weights": [0., 2., 1.]}, {
        **batches, "x": [[1, 1]]}


def vector(parts):
    return np.concatenate([np.atleast_1d(part).astype(float).ravel() for part in parts])


def measure(rust, name, case, data, operation, tolerance, *, reason=None):
    inputs = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    representation = "CSR" if data.get("csr") else "dense"
    if name == "TfidfVectorizer" or name == "text":
        representation = "documents → CSR"
    if name == "tabular":
        representation = "dense → CSR"
    models = {"tabular": ["SimpleImputer", "OneHotEncoder", "LogisticRegression"],
              "text": ["TfidfVectorizer", "TruncatedSVD"]}.get(name, [name])
    pairs = []
    for api in (API(rust), API()):
        # Each call receives an independent copy, including initializer arrays.
        fixture = json.loads(inputs)
        if case == "invalid":
            try:
                responses(api, name, fixture)
            except ValueError:
                values = [1]
            else:
                values = [0]
        elif name == "text":
            tfidf = api("TfidfVectorizer", sparse_output=True) if api.rust else api("TfidfVectorizer")
            model = api("Pipeline", steps=[("tfidf", tfidf), ("svd", api(
                "TruncatedSVD", n_components=2, random_state=42))])
            z = model.fit(fixture["x"]).transform(fixture["query"])
            values = [z @ z.T]
        else:
            values = responses(api, name, fixture)
        pairs.append(values)
    a, b = pairs
    if name == "TfidfVectorizer" and case != "invalid":
        np.testing.assert_array_equal(a.pop(0), b.pop(0))
    if case == "invalid" and b != [1]:
        raise ValueError(f"invalid fixture accepted by the reference: {name}")
    if [np.shape(v) for v in a] != [np.shape(v) for v in b]:
        raise ValueError(f"output shape mismatch: {name} {case}")
    if case == "stochastic":
        np.testing.assert_array_equal(a[0], b[0])
        for classes, labels, probabilities in (a, b):
            if not np.isin(labels, classes).all() or np.any(probabilities < 0):
                raise ValueError("invalid forest votes")
            np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=1e-12, rtol=0)
    actual, reference = vector(a), vector(b)
    gap = float(np.max(np.abs(actual - reference)))
    return dict(models=[f"{MODULES[m]}.{m}" for m in models], case=case,
                operation="reject invalid input (ValueError)" if case == "invalid" else operation,
                representation=representation, fixture=inputs,
                fixture_sha256=hashlib.sha256(inputs.encode()).hexdigest(),
                tolerance=0 if case == "invalid" else tolerance, observed=gap,
                reason=reason if gap > tolerance else None,
                rust=actual.tolist(), reference=reference.tolist())


def run(rust):
    for name, operation, tolerance, *fixtures in cases():
        for case, data in zip(("ordinary", "difficult", "invalid"), fixtures, strict=True):
            yield measure(rust, name, case, data, operation, tolerance)
    yield measure(rust, "tabular", "pipeline", dict(
        x=[[None, 1], [0, 1], [1, 1], [2, 0], [2, None], [2, 1]],
        y=[3, 3, 3, 41, 41, 41], query=[[2, 0], [0, None], [99, 1]]),
        "median → ignore unknowns → logistic labels and probabilities", 1e-6)
    yield measure(rust, "text", "pipeline", dict(
        x=["red sky", "blue sky", "red rain", "rain", "blue sky blue"],
        query=["blue sky", "red rain", "unknown"]),
        "TF-IDF → rank-2 SVD → transformed Gram matrix", 1e-9)
    yield measure(rust, "RandomForestClassifier", "stochastic", dict(
        x=[[i, i % 3] for i in range(12)], y=[3, 3, 41, 3, 3, 41, 41, 3, 41, 3, 41, 41],
        query=[[2, 1], [5, 1], [8, 2]], options=dict(n_estimators=7, random_state=42)),
        "bootstrap fit → classes, labels, probabilities", 1e-12,
        reason="Seed 42 controls each implementation separately; bootstrap and feature draws are not aligned.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="new archive path; requires committed sources")
    args = parser.parse_args()
    for pin in PIN.read_text().splitlines():
        package, expected = pin.split("==")
        if importlib.metadata.version(package) != expected:
            raise SystemExit(f"install benchmarks/requirements.txt: expected {pin}")
    paths = ["src", "bindings", "python", "Cargo.toml", "Cargo.lock", "benchmarks/fixtures",
             "benchmarks/operations.py", "benchmarks/requirements.txt"]
    revision = git("rev-parse", "HEAD")
    if args.record and git("status", "--porcelain", "--", *paths):
        raise SystemExit("commit the tested sources before recording a revision")
    with threadpool_limits(limits=1):
        records = list(run(load_bindings()))
    failures = 0
    for row in records:
        failed = row["observed"] > row["tolerance"] and not row["reason"]
        failures += failed
        print(", ".join(row["models"]), row["case"], f'{row["observed"]:.5g}',
              "FAIL" if failed else row["reason"] or "ok")
    if args.record:
        if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--", *paths):
            raise SystemExit("tested sources changed during recording")
        compiler = subprocess.check_output(["rustc", "--version"], text=True).strip()
        report = dict(revision=revision, date=datetime.now(timezone.utc).date().isoformat(),
                      reference_version=importlib.metadata.version("scikit-learn"),
                      runtime=f"{compiler} · Python {platform.python_version()} · numpy {np.__version__} · "
                              f"{platform.system()} {platform.machine()} · release, serde",
                      records=records)
        with args.record.open("x") as output:
            output.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if failures:
        raise SystemExit(f"{failures} unexpected differences")


if __name__ == "__main__":
    main()
