"""Identify Rust workers without importing either installed package in the parent."""
from hashlib import sha256
from importlib.util import MAGIC_NUMBER, cache_from_source, source_hash
from pathlib import Path
from re import fullmatch


def wrapper_digest(package, *, check_bytecode=False):
    root = Path(package.__file__).resolve().parent
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        source = path.read_bytes()
        if check_bytecode:
            # PEP 552: require a checked source hash, not a timestamp that
            # could still match a same-size edit. Workers run with -B so a
            # cold import cannot create the very cache we are checking.
            cache = Path(cache_from_source(str(path)))
            header = MAGIC_NUMBER + (3).to_bytes(4, "little") + source_hash(source)
            if not cache.is_file() or cache.read_bytes()[:16] != header:
                raise ValueError(f"expected checked-hash bytecode for {path.name}; "
                                 "run python -m compileall -f --invalidation-mode checked-hash")
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(source).digest())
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
