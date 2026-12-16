"""Regression cases for PR routing. Run with python3 .github/test_ci.py."""

import unittest

from ci import ALL, jobs_for


class CheckSelection(unittest.TestCase):
    def test_independent_changes_combine(self):
        paths = ["python/sklearn_rust/compose.py", "tests/test_full_coverage.py"]
        self.assertEqual(jobs_for(paths), {"python"})
        self.assertEqual(jobs_for(paths + ["docs/sample-weights.md"]), {"python", "playbook"})
        self.assertEqual(jobs_for(["docs/playbook.js"]), {"python", "playbook"})
        self.assertEqual(jobs_for(["proofs/Streaming.lean"]), {"lean", "playbook"})
        self.assertEqual(jobs_for(["notebooks/batch-loss.ipynb"]), {"playbook"})

    def test_shared_inputs_override_fast_paths(self):
        for path in (
            "python/sklearn_rust/__init__.py", "docs/svm.md",
            "docs/streams/app.js", "docs/benchmarks/index.html",
            ".github/workflows/ci.yml", "Cargo.lock", "pyproject.toml",
            "src/compose.rs", "tests/test_name.py\njobs=python", "unknown",
        ):
            with self.subTest(path=path):
                self.assertEqual(jobs_for(["tests/test_robust.py", path]), ALL)
        self.assertEqual(jobs_for([]), ALL)


if __name__ == "__main__":
    unittest.main()
