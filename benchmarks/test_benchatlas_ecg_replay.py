"""Offline replay checks against the archived ECG training scores."""
import copy
import json
from pathlib import Path
from subprocess import run
import sys
import tempfile
import unittest

from benchatlas_ecg_replay import replay


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "docs/research/benchatlas-746357ff/ecg-training.json"


class EcgReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recording = json.loads(RECORDING.read_text(encoding="utf-8"))

    def setUp(self):
        self.data = copy.deepcopy(self.recording)
        self.rust = self.data["models"]["rust"][0]

    def test_archived_winner(self):
        pooled, chosen = replay(self.data)
        self.assertEqual(chosen, {"class_weight": None, "power": 0.5})
        self.assertAlmostEqual(pooled[0][2], 0.61221809, places=8)

    def test_reordered_seeds(self):
        self.rust["oof"].reverse()
        self.assertEqual(replay(self.data), replay(self.recording))

    def test_missing_seed(self):
        self.rust["oof"].pop()
        with self.assertRaisesRegex(ValueError, "missing seed"):
            replay(self.data)

    def test_duplicate_seed(self):
        self.rust["oof"][1]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            replay(self.data)

    def test_nonfinite_score(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.rust["oof"][0]["macro_f1"][0] = value
                with self.assertRaisesRegex(ValueError, "finite macro F1"):
                    replay(self.data)

    def test_nonfinite_summary(self):
        self.data["pooled_f1"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite macro F1"):
            replay(self.data)

    def test_wrong_vector_length(self):
        self.rust["oof"][0]["macro_f1"].pop()
        with self.assertRaisesRegex(ValueError, "expected five scores"):
            replay(self.data)

    def test_selects_new_winner_from_scores(self):
        # A consistent synthetic recording with a different winner.
        for runs in self.data["models"].values():
            for entry in runs:
                row = [0.25, 0.25, 0.25, 0.25, 0.25]
                if entry["class_weight"] == "balanced":
                    row[-1] = 0.75
                for seed in entry["oof"]:
                    seed["macro_f1"] = row[:]
                entry["mean_f1"] = row[:]
        self.data["pooled_f1"] = [[0.25] * 5, [0.25] * 4 + [0.75]]
        self.data["chosen"] = {"class_weight": "balanced", "power": 1.0}
        pooled, chosen = replay(self.data)
        self.assertEqual(chosen, self.data["chosen"])
        self.assertEqual(pooled[1][-1], 0.75)

    def test_changed_mean(self):
        self.rust["mean_f1"][0] += 0.001
        with self.assertRaisesRegex(ValueError, "mean_f1"):
            replay(self.data)

    def test_changed_pool(self):
        self.data["pooled_f1"][1][3] += 0.001
        with self.assertRaisesRegex(ValueError, "pooled_f1"):
            replay(self.data)

    def test_changed_original_score(self):
        self.rust["oof"][0]["macro_f1"][0] += 0.001
        with self.assertRaisesRegex(ValueError, "mean_f1"):
            replay(self.data)

    def test_changed_winner_cli(self):
        self.data["chosen"]["power"] = 0.25
        with tempfile.TemporaryDirectory() as folder:
            altered = Path(folder) / "ecg-training.json"
            altered.write_text(json.dumps(self.data), encoding="utf-8")
            result = run([sys.executable, str(ROOT / "benchmarks/benchatlas_ecg_replay.py"),
                          str(altered)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("chosen: does not match replay", result.stderr)


if __name__ == "__main__":
    unittest.main()
