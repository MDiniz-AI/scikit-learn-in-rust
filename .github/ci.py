"""Select CI jobs from the files in GitHub's actual PR merge tree."""

import json
import os
import re
import subprocess


ALL = {"native", "python", "benchmarks", "lean", "playbook"}


def jobs_for(paths):
    jobs = set()
    for path in paths:
        if path in {"python/sklearn_rust/__init__.py", "docs/svm.md"}:
            # The catalog reads __all__, and Rust includes the SVM guide.
            return ALL
        if re.fullmatch(r"python/sklearn_rust/\w+\.py|tests/test_\w+\.py", path):
            jobs.add("python")
        elif path == "docs/playbook.js":
            # tests/test_playbook.py executes the embedded Python lessons.
            jobs.update(("python", "playbook"))
        elif re.fullmatch(r"proofs/\w+\.lean", path):
            # The staged evidence dashboard also checks theorem links.
            jobs.update(("lean", "playbook"))
        elif path in {"README.md", "CONTRIBUTING.md"} or re.fullmatch(
            r"docs/[\w-]+\.(md|html|css|js)|notebooks/[\w-]+\.ipynb", path
        ):
            jobs.add("playbook")
        else:
            # In particular, benchmarks embed files from docs/streams/ and
            # docs/benchmarks/. Don't skip Rust for an entire directory.
            return ALL
    return jobs or ALL


def plan():
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return ALL
    with open(os.environ["GITHUB_EVENT_PATH"]) as event:
        pr = json.load(event)["pull_request"]
    try:
        # A depth-two checkout includes both parents. Check them before
        # narrowing the suite, including on a re-run after the base moved.
        parents = subprocess.check_output(["git", "rev-parse", "HEAD^1", "HEAD^2"])
        if parents.decode().split() != [pr["base"]["sha"], pr["head"]["sha"]]:
            return ALL
        # Treat moves as deletion + addition, and never interpret file names
        # as shell commands, line breaks or workflow output directives.
        diff = subprocess.check_output(
            ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD", "--"]
        )
    except subprocess.CalledProcessError:
        return ALL
    return jobs_for(os.fsdecode(diff).removesuffix("\0").split("\0"))


if __name__ == "__main__":
    print("jobs=" + json.dumps(sorted(plan())))
