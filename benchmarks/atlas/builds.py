"""Identify Rust workers without importing either installed package in the parent."""
from hashlib import sha256
from pathlib import Path
from re import fullmatch


def wrapper_digest(package):
    root = Path(package.__file__).resolve().parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def check_builds(trial, observed, wrappers_only, *, legacy=False):
    """Require one stable build per Rust engine across all rounds and cases."""
    for engine in ("rust", "baseline"):
        if engine not in trial:
            continue
        run = trial[engine]
        identity = run.get("extension_sha256"), run.get("wrapper_sha256")
        for field, digest in zip(("extension", "wrapper"), identity):
            if field == "wrapper" and legacy and not wrappers_only and digest is None:
                continue
            if not isinstance(digest, str) or not fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"missing or invalid {engine} {field} digest")
        if observed.setdefault(engine, identity) != identity:
            raise ValueError(f"mixed {engine} builds")
    if "baseline" in trial:
        old, new = observed["baseline"], observed["rust"]
        if wrappers_only:
            if old[0] != new[0] or old[1] == new[1]:
                raise ValueError("need different Python wrappers over the same Rust extension")
        elif old[0] == new[0]:
            raise ValueError("need two distinct Rust builds")
