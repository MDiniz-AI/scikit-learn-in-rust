"""Synthetic offline validation for the three-engine recording prefix."""
from copy import deepcopy
from hashlib import sha256
import json
import random
import unittest

from benchatlas_resume import recorded_orders, validate_prefix


BUILDS = {"rust": ("1" * 64, "2" * 64), "baseline": ("3" * 64, "4" * 64)}
ENGINES = ["rust", "baseline", "sklearn"]
SELECTION = (("one", "ridge", ""), ("two", "ridge", ""), ("three", "ridge", ""))


def encode(*rows):
    return b"".join(json.dumps(row, allow_nan=False).encode() + b"\n" for row in rows)


def stub_recording(rounds, start=0, rng=None):
    """A deterministic stand-in for worker calls; keeps the real launch rule."""
    rng = rng if rng is not None else random.Random(42)
    rows, calls = [], []
    for case in SELECTION[start:]:
        name, model, tag = case
        row = dict(name=name, model=model, tag=tag, seed=42, shape=[3, 2, 1],
                   nnz=[], metric="rmse", sha256="5" * 64, truth_sha256="6" * 64,
                   target_shape=[3], naive=2., estimator="Ridge", options={"alpha": 1.},
                   sklearn_options={"alpha": 1.}, ridge_reference=None, ridge_errors=None,
                   source=dict(revision="data", hashes={"train": "7" * 64}, split="fixed"),
                   quality={engine: {"score": 1., "sha256": "8" * 64} for engine in ENGINES},
                   trials=[])
        # Independently spell out the recorder's permutation/reversal rule.
        order = ENGINES.copy()
        for index in range(rounds):
            if index % 2 == 0 or rounds == 1:
                rng.shuffle(order)
            launch = order if index % 2 == 0 or rounds == 1 else order[::-1]
            trial = {}
            for engine in launch:
                calls.append((case, index, engine))
                stats = dict(trials_ms=[2., 4.], median_ms=3., cpu_trials_ms=[1., 3.],
                             cpu_median_ms=2., baseline_mib=10., peak_mib=11., extra_mib=1.)
                run = dict(fit=stats.copy(), predict=stats.copy(), warnings=[])
                if engine in BUILDS:
                    run["extension_sha256"], run["wrapper_sha256"] = BUILDS[engine]
                trial[engine] = run
            row["trials"].append(trial)
        rows.append(row)
    return rows, calls


def fixture(rounds=4):
    rows, calls = stub_recording(rounds)
    screen = encode({"benchmark_version": 7}, *rows)
    host = dict(benchmark_version=7, cpu="fixture", host="fixture", threads=1, seed=42,
                cpu_timer="process_time_ns", cpu_resolution_s=1e-9, python="3.12",
                numpy="fixture", scipy="fixture", pandas=None, pyarrow=None, psutil="fixture",
                sklearn="fixture", rounds=rounds, repeats=2, check_ridge=False, profile_csr=False,
                screen_sha256=sha256(screen).hexdigest(), baseline_revision="old",
                candidate_revision="new", runner_sha256="9" * 64)
    return host, rows, screen, calls


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.host, self.rows, self.screen, _ = fixture()

    def validate(self, data, **overrides):
        params = dict(screen=self.screen, expected_host=self.host, selection=SELECTION,
                      expected_builds=BUILDS)
        params.update(overrides)
        return validate_prefix(data, **params)

    def test_interruption_and_rng_state(self):
        for rounds in (1, 4, 6):
            host, rows, screen, calls = fixture(rounds)
            for count in range(len(rows) + 1):
                with self.subTest(rounds=rounds, completed=count):
                    data = encode(host, *rows[:count])
                    before = bytes(data)
                    prefix = self.validate(data, screen=screen, expected_host=host)
                    remaining, resumed_calls = stub_recording(rounds, count, prefix.rng)
                    self.assertEqual(prefix.data, before)
                    self.assertEqual(prefix.completed, SELECTION[:count])
                    self.assertEqual(prefix.remaining, SELECTION[count:])
                    self.assertEqual(prefix.builds, BUILDS)
                    self.assertEqual(prefix.data + encode(*remaining), encode(host, *rows))
                    self.assertEqual(resumed_calls, calls[count * rounds * len(ENGINES):])

    def test_seeded_orders_not_only_reversals(self):
        original = self.rows[0]["trials"]
        altered = deepcopy(self.rows[0])
        altered["trials"][:2] = original[1::-1]
        with self.assertRaisesRegex(ValueError, "seeded engine order"):
            self.validate(encode(self.host, altered))

    def test_truncated_and_duplicate_key_json(self):
        data = encode(self.host, self.rows[0])
        for bad in (data[:-1], data[:-10] + b"\n", data + b"\n",
                    data.replace(b'"rounds": 4', b'"rounds": 4, "rounds": 4', 1)):
            with self.subTest(data=bad[-30:]), self.assertRaises(ValueError):
                self.validate(bad)

    def test_host_changes_and_screen_digest(self):
        for field, value in (("rounds", 6), ("runner_sha256", "a" * 64),
                             ("baseline_revision", "other"), ("cpu_timer", "wall")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed host"):
                self.validate(encode(dict(self.host, **{field: value})))
        with self.assertRaisesRegex(ValueError, "screen digest"):
            self.validate(encode(self.host), screen=b" " + self.screen)

    def test_exact_prefix_not_dataset_membership(self):
        for rows in ([self.rows[1]], [self.rows[0], self.rows[0]],
                     [self.rows[0], self.rows[2]], self.rows + [self.rows[2]]):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                self.validate(encode(self.host, *rows))
        with self.assertRaisesRegex(ValueError, "unique frozen"):
            self.validate(encode(self.host), selection=SELECTION[:1] * 2)

    def test_identity_data_and_options_changes(self):
        for field, value in (("sha256", "a" * 64), ("truth_sha256", "b" * 64),
                             ("options", {"alpha": 2.}), ("seed", 7)):
            row = dict(self.rows[0], **{field: value})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed"):
                self.validate(encode(self.host, row))
        for field, value in (("split", "new split"), ("hashes", {}), ("revision", "new revision")):
            row = deepcopy(self.rows[0])
            row["source"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "changed dataset"):
                self.validate(encode(self.host, row))

    def test_expected_and_recorded_builds_must_match(self):
        for engine, identity in BUILDS.items():
            for index, field in enumerate(("extension_sha256", "wrapper_sha256")):
                with self.subTest(engine=engine, field=field):
                    other = dict(BUILDS)
                    modified = list(identity)
                    modified[index] = "a" * 64
                    other[engine] = tuple(modified)
                    with self.assertRaisesRegex(ValueError, "mixed"):
                        self.validate(encode(self.host, self.rows[0]), expected_builds=other)
                    row = deepcopy(self.rows[0])
                    row["trials"][-1][engine][field] = "b" * 64
                    with self.assertRaisesRegex(ValueError, "mixed"):
                        self.validate(encode(self.host, row))
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.validate(encode(self.host), expected_builds=dict(BUILDS, rust=("short", "2" * 64)))

    def test_missing_round_or_worker_measurement(self):
        for change in ("round", "engine", "timing", "cpu"):
            row = deepcopy(self.rows[0])
            if change == "round":
                row["trials"].pop()
            elif change == "engine":
                del row["trials"][0]["sklearn"]
            elif change == "timing":
                row["trials"][0]["rust"]["fit"]["trials_ms"] = [2.]
            else:
                row["trials"][0]["rust"]["fit"]["cpu_trials_ms"] = [0., 3.]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(encode(self.host, row))

    def test_recorded_orders_match_independent_stub(self):
        for rounds in (1, 4, 6):
            _, calls = stub_recording(rounds)
            rng = random.Random(42)
            expected = [engine for _, _, engine in calls]
            actual = [engine for _ in SELECTION for order in recorded_orders(rounds, rng)
                      for engine in order]
            self.assertEqual(actual, expected)

    def test_invalid_control_prediction(self):
        row = deepcopy(self.rows[0])
        row["quality"]["sklearn"]["score"] = 3.
        with self.assertRaisesRegex(ValueError, "changed sklearn control"):
            self.validate(encode(self.host, row))


if __name__ == "__main__":
    unittest.main()
