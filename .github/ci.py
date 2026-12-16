"""Select CI jobs from the files in GitHub's actual PR merge tree."""

import json
import os
import re
import subprocess


ALL = {"native", "python", "benchmarks", "lean", "playbook"}


def jobs_for(paths):
    jobs = set()
    for path in paths:
        if path in {"python/sklearn_rust/__init__.py", "bindings/src/lib.rs", "docs/svm.md"}:
            # Keep both export lists and the guide included by Rust on the full route.
            return ALL
        if re.fullmatch(r"python/sklearn_rust/\w+\.py|tests/test_\w+\.py|bindings/src/\w+\.rs", path):
            # The Python job formats, lints and builds both PyO3 feature sets.
            jobs.add("python")
        elif re.fullmatch(r"tests/\w+\.rs", path):
            jobs.add("native")
        elif path == "docs/playbook.js":
            # tests/test_playbook.py executes the embedded Python lessons.
            jobs.update(("python", "playbook"))
        elif re.fullmatch(r"proofs/\w+\.lean", path):
            # The staged evidence dashboard also checks theorem links.
            jobs.update(("lean", "playbook"))
        elif path in {"README.md", "CONTRIBUTING.md", "CHANGELOG.md"} or re.fullmatch(
            r"docs/[\w-]+\.(md|html|css|js)|notebooks/[\w-]+\.ipynb", path
        ):
            jobs.add("playbook")
        else:
            # In particular, benchmarks embed files from docs/streams/ and
            # docs/benchmarks/. Don't skip Rust for an entire directory.
            return ALL
    if references_for(paths):
        jobs.add("benchmarks")
    return jobs or ALL


def references_for(paths):
    # Only emit known Cargo targets. The complete set runs overnight.
    inputs = {
        "svm_reference": ("src/svm.", "src/svm/", "bindings/src/svm.rs", "tests/svm_"),
        "seed_reference": ("src/mt19937", "src/cluster/centroid.rs", "src/linear_model/robust.rs"),
        "selection_reference": ("src/compose.", "src/compose/", "src/model_selection"),
    }
    return [
        target for target, prefixes in inputs.items()
        if any(path.startswith((*prefixes, f"benchmarks/tests/{target}")) for path in paths)
    ]


def changed_files():
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return []
    with open(os.environ["GITHUB_EVENT_PATH"]) as event:
        pr = json.load(event)["pull_request"]
    try:
        # A depth-two checkout includes both parents. Check them before
        # narrowing the suite, including on a re-run after the base moved.
        parents = subprocess.check_output(["git", "rev-parse", "HEAD^1", "HEAD^2"])
        if parents.decode().split() != [pr["base"]["sha"], pr["head"]["sha"]]:
            return []
        # Treat moves as deletion + addition, and never interpret file names
        # as shell commands, line breaks or workflow output directives.
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD", "--"]
        )
    except subprocess.CalledProcessError:
        return []
    return os.fsdecode(diff).removesuffix("\0").split("\0")


if __name__ == "__main__":
    paths = changed_files()
    print("jobs=" + json.dumps(sorted(jobs_for(paths))))
    print("references=" + " ".join(references_for(paths)))
