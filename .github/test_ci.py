"""Regression cases for PR routing. Run with python3 .github/test_ci.py."""

import unittest

from ci import ALL, jobs_for, references_for


class CheckSelection(unittest.TestCase):
    def test_independent_changes_combine(self):
        paths = ["python/sklearn_rust/compose.py", "tests/test_full_coverage.py"]
        self.assertEqual(jobs_for(paths), {"python"})
        self.assertEqual(jobs_for(paths + ["docs/sample-weights.md"]), {"python", "playbook"})
        self.assertEqual(jobs_for(["docs/playbook.js"]), {"python", "playbook"})
        self.assertEqual(jobs_for(["proofs/Streaming.lean"]), {"lean", "playbook"})
        self.assertEqual(jobs_for(["notebooks/batch-loss.ipynb"]), {"playbook"})

    def test_crate_local_changes_keep_their_checks(self):
        paths = ["bindings/src/encoders.rs", "tests/test_full_coverage.py"]
        self.assertEqual(jobs_for(paths), {"python"})
        self.assertEqual(jobs_for(["tests/ridge.rs"]), {"native"})
        self.assertEqual(jobs_for(paths + ["tests/ridge.rs"]), {"native", "python"})
        self.assertEqual(jobs_for(["tests/svm_one_class.rs"]), {"native", "benchmarks"})
        self.assertEqual(jobs_for(["bindings/src/svm.rs"]), {"python", "benchmarks"})

    def test_release_notes_add_guide_checks_without_overriding_the_change(self):
        notes = ["CHANGELOG.md"]
        self.assertEqual(jobs_for(notes), {"playbook"})
        self.assertEqual(jobs_for(notes + ["python/sklearn_rust/model_selection.py"]),
                         {"python", "playbook"})
        self.assertEqual(jobs_for(notes + ["tests/svm_kernel.rs"]),
                         {"native", "benchmarks", "playbook"})
        self.assertEqual(jobs_for(notes + ["Cargo.toml", "Cargo.lock"]), ALL)
        self.assertEqual(jobs_for(notes + ["tools/src/release_notes.rs"]), ALL)

    def test_shared_inputs_override_fast_paths(self):
        for path in (
            "python/sklearn_rust/__init__.py", "bindings/src/lib.rs", "docs/svm.md",
            "bindings/Cargo.toml", "bindings/src/nested/new.rs", "tests/fixtures/example.rs",
            "docs/streams/app.js", "docs/benchmarks/index.html",
            ".github/workflows/ci.yml", "Cargo.lock", "pyproject.toml",
            "src/compose.rs", "tests/test_name.py\njobs=python", "unknown",
        ):
            with self.subTest(path=path):
                self.assertEqual(jobs_for(["tests/test_robust.py", path]), ALL)
        self.assertEqual(jobs_for([]), ALL)

    def test_affected_references_are_unique_known_cargo_targets(self):
        paths = [
            "src/svm/smo/sigmoid.rs", "tests/svm_one_class.rs",
            "src/cluster/centroid.rs", "benchmarks/tests/selection_reference.rs",
            "benchmarks/tests/untrusted_reference.rs",
        ]
        self.assertEqual(
            sorted(references_for(paths)),
            ["seed_reference", "selection_reference", "svm_reference"],
        )
        self.assertEqual(references_for(["python/sklearn_rust/compose.py"]), [])
        self.assertEqual(references_for(["src/mt19937/sampling.rs"]), ["seed_reference"])


if __name__ == "__main__":
    unittest.main()
