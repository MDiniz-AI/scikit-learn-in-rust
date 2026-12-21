"""Offline validation of a BenchAtlas v7 prefix before resuming a recording.

The caller must provide independently prepared current host metadata, Rust
worker identities and the ordered case selection. No input is repaired and
no worker is launched here. Keep this module outside atlas/ so the existing
v7 recorder's source digest is unchanged.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import random
from re import fullmatch

from atlas.builds import check_builds
from benchatlas_report import validate_quality, validate_trial


ENGINES = ("rust", "baseline", "sklearn")
CASE_FIELDS = ("name", "model", "tag", "seed", "shape", "nnz", "metric",
               "sha256", "truth_sha256", "target_shape", "naive", "estimator",
               "options", "sklearn_options", "ridge_reference")
HOST_FIELDS = ("benchmark_version", "cpu", "host", "threads", "seed",
               "cpu_timer", "cpu_resolution_s", "python", "numpy", "scipy",
               "pandas", "pyarrow", "psutil", "sklearn", "rounds", "repeats",
               "check_ridge", "profile_csr", "screen_sha256",
               "baseline_revision", "candidate_revision", "runner_sha256")


@dataclass
class ValidatedPrefix:
    data: bytes
    completed: tuple
    remaining: tuple
    builds: dict
    rng: random.Random


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def nonfinite(token):
    raise ValueError(f"non-finite JSON value: {token}")


def records(data):
    """Require newline-terminated JSON objects, including the final row."""
    if not data or not data.endswith(b"\n"):
        raise ValueError("missing or truncated JSONL line")
    result = []
    for line in data.splitlines():
        value = json.loads(line, object_pairs_hook=unique_object,
                           parse_constant=nonfinite)
        if not isinstance(value, dict):
            raise ValueError("expected JSONL objects")
        result.append(value)
    return result


def key(row):
    return row["name"], row["model"], row["tag"]


def same(left, right):
    # Do not let Python's bool/int equality conceal changed JSON settings.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False)


def recorded_orders(rounds, rng):
    """Mirror workload_curve.engine_orders without importing NumPy/BLAS."""
    current = list(ENGINES)
    for index in range(rounds):
        if rounds >= 4 and index % 2:
            yield current[::-1]
        else:
            rng.shuffle(current)
            yield current.copy()



def validate_diagnostics(row, trial, reference_trial):
    """Check the fitted diagnostics and warnings required by final replay."""
    case = key(row)
    estimator = row["estimator"]
    required = {"warnings"}
    fields = ("warnings", "iterations", "inertia", "centers_sha256")
    if estimator in ("LogisticRegression", "QuantileRegressor", "KMeans"):
        required.add("iterations")
    if estimator == "KMeans":
        required.update(("inertia", "centers_sha256"))

    for engine in ENGINES:
        run, original = trial[engine], reference_trial[engine]
        # Every recorded worker supplies warnings. Models that expose
        # fitted diagnostics must supply them even when both Rust builds
        # would otherwise appear to agree by having missing values.
        for field in sorted(required):
            if field not in run or field not in original:
                raise ValueError(f"{case}: missing {engine} {field}")
        if not isinstance(run["warnings"], list) or not all(
                isinstance(w, str) for w in run["warnings"]):
            raise ValueError(f"{case}: invalid {engine} warnings")
        if "iterations" in required and (
                type(run["iterations"]) is not int or run["iterations"] < 0):
            raise ValueError(f"{case}: invalid {engine} iterations")
        if estimator == "KMeans":
            if (type(run["inertia"]) not in (int, float) or not isfinite(run["inertia"])
                    or run["inertia"] < 0):
                raise ValueError(f"{case}: invalid {engine} inertia")
            digest = run["centers_sha256"]
            if not isinstance(digest, str) or not fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{case}: invalid {engine} centers_sha256")
        # Final replay compares frozen controls, and the candidate's
        # warnings, without requiring candidate diagnostics to equal the
        # previous candidate. Do not conflate absent fields with null.
        for field in fields if engine != "rust" else ("warnings",):
            if ((field in run) != (field in original)
                    or (field in run and not same(run[field], original[field]))):
                raise ValueError(f"{case}: changed {engine} {field}")

    if estimator == "KMeans" and any(
            not same(trial["baseline"][field], trial["rust"][field])
            for field in ("iterations", "inertia", "centers_sha256")):
        raise ValueError(f"{case}: changed Lloyd fit")


def validate_prefix(data, screen, expected_host, selection, expected_builds):
    """Validate a prefix, returning its original bytes and next RNG state.

    selection is the *planned* ordered sequence of (name, model, tag) keys.
    expected_builds maps both Rust engine names to their (extension, wrapper)
    digests, checked independently against the installations before resuming.
    This supports v7 three-engine recordings with every case in the frozen
    screen, not the special historical screen extension for Taxi.
    """
    try:
        return _validate_prefix(data, screen, expected_host, selection, expected_builds)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed prefix or plan: {exc}") from exc


def _validate_prefix(data, screen, expected_host, selection, expected_builds):
    host, *rows = records(data)
    _, *frozen = records(screen)
    if not all(field in expected_host for field in HOST_FIELDS):
        raise ValueError("incomplete expected host metadata")
    if not same(host, expected_host):
        raise ValueError("changed host, settings or revisions")
    if host["benchmark_version"] != 7 or host["threads"] != 1 or host["seed"] != 42:
        raise ValueError("expected the v7 single-thread seeded recorder")
    if host["cpu_timer"] != "process_time_ns" or not (
            isfinite(host["cpu_resolution_s"]) and 0 < host["cpu_resolution_s"] < 1):
        raise ValueError("expected process CPU clock and resolution")
    if host["screen_sha256"] != sha256(screen).hexdigest():
        raise ValueError("frozen screen digest differs")
    for field in ("runner_sha256", "screen_sha256"):
        if not isinstance(host[field], str) or not fullmatch("[0-9a-f]{64}", host[field]):
            raise ValueError(f"invalid {field}")
    for field in ("baseline_revision", "candidate_revision"):
        if not isinstance(host[field], str) or not host[field]:
            raise ValueError(f"missing {field}")
    rounds, repeats = host["rounds"], host["repeats"]
    if (type(rounds) is not int or type(repeats) is not int or repeats < 1
            or (rounds != 1 and (rounds < 4 or rounds % 2))):
        raise ValueError("invalid rounds or repeats")
    cases = {key(row): row for row in frozen}
    if not cases or len(cases) != len(frozen):
        raise ValueError("expected unique frozen cases")
    selection = tuple(selection)
    if (not selection or len(selection) != len(set(selection))
            or any(case not in cases for case in selection)):
        raise ValueError("expected a unique frozen case selection")
    if len(rows) > len(selection):
        raise ValueError("recording exceeds planned selection")
    if set(expected_builds) != {"rust", "baseline"}:
        raise ValueError("both expected Rust builds are required")
    builds = {engine: tuple(identity) for engine, identity in expected_builds.items()}
    # Check both pairs even for a header-only prefix.
    check_builds({engine: dict(zip(("extension_sha256", "wrapper_sha256"), identity,
                                   strict=True))
                  for engine, identity in builds.items()}, builds, host.get("wrappers_only", False))
    rng = random.Random(host["seed"])
    for index, row in enumerate(rows):
        case = key(row)
        if case != selection[index]:
            raise ValueError(f"case {index + 1}: not an exact prefix of the selection")
        reference = cases[case]
        for field in CASE_FIELDS:
            if not same(row[field], reference[field]):
                raise ValueError(f"{case}: changed {field}")
        source, original = row["source"], reference["source"]
        for field in ("revision", "hashes", "split"):
            if field not in source or field not in original or not same(source[field], original[field]):
                raise ValueError(f"{case}: changed dataset {field}")
        # Other preparation controls must also agree, except separately
        # measured shared PCA elapsed time (the report's replay rule).
        if not same({k: v for k, v in source.items() if k != "shared_pca_ms"},
                    {k: v for k, v in original.items() if k != "shared_pca_ms"}):
            raise ValueError(f"{case}: changed dataset provenance")
        validate_quality(row, host, case)
        for engine in ("baseline", "sklearn"):
            if not same(row["quality"][engine], reference["quality"][engine]):
                raise ValueError(f"{case}: changed {engine} control results")
        if len(row["trials"]) != rounds:
            raise ValueError(f"{case}: incomplete rounds")
        reference_trials = reference["trials"]
        if len(reference_trials) not in (1, rounds):
            raise ValueError(f"{case}: expected one or matching frozen reference rounds")
        for round_index, (trial, order) in enumerate(zip(
                row["trials"], recorded_orders(rounds, rng), strict=True)):
            original_trial = reference_trials[0 if len(reference_trials) == 1 else round_index]
            if list(trial) != order:
                raise ValueError(f"{case}: changed seeded engine order")
            validate_trial(trial, repeats, cpu=True, online=row["model"] == "online")
            check_builds(trial, builds, host.get("wrappers_only", False))
            validate_diagnostics(row, trial, original_trial)
            if row["estimator"] == "LogisticRegression":
                first = row["trials"][0]
                if (trial["baseline"]["iterations"] != trial["rust"]["iterations"]
                        or any(trial[e]["iterations"] != first[e]["iterations"] for e in ENGINES)):
                    raise ValueError(f"{case}: changed logistic iterations")
    return ValidatedPrefix(data, selection[:len(rows)], selection[len(rows):], builds, rng)
