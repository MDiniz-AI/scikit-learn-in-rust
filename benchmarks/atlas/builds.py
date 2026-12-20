"""Identify Rust workers without importing either installed package in the parent."""
from hashlib import sha256
from pathlib import Path


def wrapper_digest(package):
    root = Path(package.__file__).resolve().parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def check_builds(trial, observed, wrappers_only):
    """Require one stable build per Rust engine across all rounds and cases."""
    for engine in ("rust", "baseline"):
        if engine not in trial:
            continue
        run = trial[engine]
        wrapper = run.get("wrapper_sha256")
        if wrappers_only and (not isinstance(wrapper, str) or len(wrapper) != 64):
            raise ValueError(f"missing {engine} wrapper digest")
        identity = run["extension_sha256"], wrapper
        if observed.setdefault(engine, identity) != identity:
            raise ValueError(f"mixed {engine} builds")
    if "baseline" in trial:
        old, new = observed["baseline"], observed["rust"]
        if wrappers_only:
            if old[0] != new[0] or old[1] == new[1]:
                raise ValueError("need different Python wrappers over the same Rust extension")
        elif old[0] == new[0]:
            raise ValueError("need two distinct Rust builds")
