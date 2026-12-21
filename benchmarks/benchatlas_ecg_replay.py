"""Replay the ECG decision grid using only recorded training macro F1 scores."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ENGINES = ("rust", "sklearn")
WEIGHTS = (None, "balanced")
POWERS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = tuple(range(42, 47))


def vector(values, label):
    if not isinstance(values, list) or len(values) != len(POWERS):
        raise ValueError(f"{label}: expected five scores")
    if not all(type(v) in (int, float) and 0 <= v <= 1 and isfinite(v) for v in values):
        raise ValueError(f"{label}: expected finite macro F1 scores in [0, 1]")
    return values


def check_scores(actual, saved, label):
    if not all(isclose(a, b, rel_tol=0, abs_tol=1e-12)
               for a, b in zip(actual, vector(saved, label))):
        raise ValueError(f"{label}: does not match replay")


def replay(recording):
    """Recompute each engine mean, the pooled grid and its unique winner."""
    if recording["seeds"] != list(SEEDS) or any(type(s) is not int for s in recording["seeds"]):
        raise ValueError("expected declared seeds 42–46")
    if recording["powers"] != list(POWERS) or any(
            type(p) not in (int, float) for p in recording["powers"]):
        raise ValueError("unexpected decision powers")
    if set(recording["models"]) != set(ENGINES):
        raise ValueError("expected both Rust and scikit-learn")
    means = {}
    for engine in ENGINES:
        runs = recording["models"][engine]
        if len(runs) != len(WEIGHTS) or {r["class_weight"] for r in runs} != set(WEIGHTS):
            raise ValueError(f"{engine}: expected both weight choices")
        for run in runs:
            weight = run["class_weight"]
            label = f"{engine}/{weight}"
            scores = {}
            for row in run["oof"]:
                seed = row["seed"]
                if type(seed) is not int or seed not in SEEDS or seed in scores:
                    raise ValueError(f"{label}: unexpected or duplicate seed {seed!r}")
                scores[seed] = vector(row["macro_f1"], f"{label}/seed {seed}")
            if set(scores) != set(SEEDS):
                raise ValueError(f"{label}: missing seed")
            averages = [mean(scores[s][i] for s in SEEDS) for i in range(len(POWERS))]
            check_scores(averages, run["mean_f1"], f"{label} mean_f1")
            means[engine, weight] = averages

    pooled = [[mean(means[engine, weight][i] for engine in ENGINES)
               for i in range(len(POWERS))] for weight in WEIGHTS]
    saved = recording["pooled_f1"]
    if not isinstance(saved, list) or len(saved) != len(WEIGHTS):
        raise ValueError("pooled_f1: expected two weight rows")
    for weight, actual, row in zip(WEIGHTS, pooled, saved):
        check_scores(actual, row, f"{weight} pooled_f1")

    best = max(max(row) for row in pooled)
    winners = [(weight, power) for weight, row in zip(WEIGHTS, pooled)
               for power, score in zip(POWERS, row) if score == best]
    if len(winners) != 1:
        raise ValueError("non-unique winner")
    weight, power = winners[0]
    chosen = {"class_weight": weight, "power": power}
    if recording["chosen"] != chosen:
        raise ValueError("chosen: does not match replay")
    return pooled, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    try:
        with args.recording.open(encoding="utf-8") as f:
            pooled, chosen = replay(json.load(f))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")

    print("Training macro F1 (mean over five seeds and both libraries)")
    print(f"{'class_weight':<13}" + "".join(f"{power:>12g}" for power in POWERS))
    for weight, row in zip(WEIGHTS, pooled):
        print(f"{str(weight):<13}" + "".join(f"{score:>12.8f}" for score in row))
    best = pooled[WEIGHTS.index(chosen["class_weight"])][POWERS.index(chosen["power"])]
    print(f"Chosen: class_weight={chosen['class_weight']}, power={chosen['power']:g}, "
          f"macro F1={best:.8f}")
    print("Verified mean_f1, pooled_f1 and chosen. No models were fitted.")


if __name__ == "__main__":
    main()
