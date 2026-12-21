"""Offline checks for the archived Extra Trees response comparisons."""
import copy
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from subprocess import run
import sys
import tempfile
import unittest

from benchatlas_forest_lanes_replay import load_recording, replay, verify_published


ROOT = Path(__file__).resolve().parents[1]
RECORDING = ROOT / "docs/research/forest-lanes.jsonl"
SCRIPT = ROOT / "benchmarks/benchatlas_forest_lanes_replay.py"


class ForestLanesReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host, cls.rows = load_recording(RECORDING)

    def setUp(self):
        self.data = copy.deepcopy(self.rows)
        self.bike = next(row for row in self.data if row["name"] == "bike")
        self.fraud = next(row for row in self.data if row["name"] == "fraud")

    def test_archived_results(self):
        cases, totals = replay(self.host, self.rows)
        verify_published(cases, totals)
        for engine, elapsed, cpu, saving in (("baseline", 42, 51, "31.01"),
                                              ("sklearn", 45, 54, "36.22")):
            self.assertEqual(totals[engine]["elapsed_wins"], elapsed)
            self.assertEqual(totals[engine]["cpu_wins"], cpu)
            self.assertEqual(round(totals[engine]["cpu_saving"], 2), Fraction(saving))
            self.assertEqual(cases["bike"][engine]["elapsed_wins"], 1)
            self.assertEqual(cases["bike"][engine]["cpu_wins"], 6)

    def test_broken_reversal(self):
        self.bike["trials"][1] = dict(reversed(list(self.bike["trials"][1].items())))
        with self.assertRaisesRegex(ValueError, "reversed engine order"):
            replay(self.host, self.data)

    def test_missing_calls(self):
        for clock in ("trials_ms", "cpu_trials_ms"):
            with self.subTest(clock=clock):
                prediction = self.bike["trials"][0]["rust"]["predict"]
                removed = prediction[clock].pop()
                with self.assertRaisesRegex(ValueError, "expected 2 response calls"):
                    replay(self.host, self.data)
                prediction[clock].append(removed)

    def test_missing_round_or_engine(self):
        removed = self.bike["trials"].pop()
        with self.assertRaisesRegex(ValueError, "six paired rounds"):
            replay(self.host, self.data)
        self.bike["trials"].append(removed)
        del self.bike["trials"][0]["sklearn"]
        with self.assertRaisesRegex(ValueError, "engine measurements"):
            replay(self.host, self.data)

    def test_nonfinite_or_invalid_time(self):
        prediction = self.bike["trials"][0]["rust"]["predict"]
        for value in (float("nan"), float("inf"), float("-inf"), 0, -1, True, "2"):
            with self.subTest(value=value):
                prediction["cpu_trials_ms"][0] = value
                with self.assertRaisesRegex(ValueError, "positive finite response times"):
                    replay(self.host, self.data)

    def test_ties_not_wins_and_unrounded_medians(self):
        round_ = self.fraud["trials"][0]
        # Exactly tied against baseline: neither clock adds a win.
        for clock in ("trials_ms", "cpu_trials_ms"):
            round_["baseline"]["predict"][clock] = round_["rust"]["predict"][clock][:]
        cases, totals = replay(self.host, self.data)
        self.assertEqual(cases["fraud"]["baseline"]["elapsed_wins"], 5)
        self.assertEqual(cases["fraud"]["baseline"]["cpu_wins"], 5)
        self.assertEqual(totals["baseline"]["elapsed_ties"], 1)
        self.assertEqual(totals["baseline"]["cpu_ties"], 1)
        with self.assertRaisesRegex(ValueError, "wins differ"):
            verify_published(cases, totals)

        # A strictly better raw median, despite both times rounding to 1.00.
        round_["rust"]["predict"]["trials_ms"] = [Decimal("1.000"), Decimal("1.002")]
        round_["baseline"]["predict"]["trials_ms"] = [Decimal("1.001"), Decimal("1.003")]
        cases, _ = replay(self.host, self.data)
        self.assertEqual(cases["fraud"]["baseline"]["elapsed_wins"], 6)
        self.assertEqual(cases["fraud"]["baseline"]["elapsed_ties"], 0)

    def test_ignores_cached_medians(self):
        prediction = self.bike["trials"][0]["rust"]["predict"]
        prediction["median_ms"] = 9999
        prediction["cpu_median_ms"] = 9999
        self.assertEqual(replay(self.host, self.data), replay(self.host, self.rows))

    def test_missing_or_duplicate_dataset(self):
        with self.assertRaisesRegex(ValueError, "missing Extra Trees cases"):
            replay(self.host, self.data[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate Extra Trees case"):
            replay(self.host, self.data + [self.data[0]])

    def test_cli(self):
        result = run([sys.executable, "-S", str(SCRIPT), str(RECORDING)],
                     capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("42/54 elapsed, 51/54 CPU", result.stdout)
        self.assertIn("45/54 elapsed, 54/54 CPU", result.stdout)
        self.assertIn("31.01%", result.stdout)
        self.assertIn("36.22%", result.stdout)

    def test_cli_rejects_duplicate_engine_key(self):
        with tempfile.TemporaryDirectory() as folder:
            partial = Path(folder) / "duplicate.jsonl"
            partial.write_text('{"rounds": 6, "rounds": 6}\n', encoding="utf-8")
            result = run([sys.executable, "-S", str(SCRIPT), str(partial)],
                         capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("duplicate JSON key", result.stderr)


if __name__ == "__main__":
    unittest.main()
