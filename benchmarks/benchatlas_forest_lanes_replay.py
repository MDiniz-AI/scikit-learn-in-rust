"""Replay the Extra Trees response wins from archived paired trial timings."""
import argparse
from decimal import Decimal
from fractions import Fraction
import json
from math import isfinite
from pathlib import Path
from statistics import median


ENGINES = ("baseline", "rust", "sklearn")
REFERENCES = ("baseline", "sklearn")
DATASETS = ("cancer", "concrete", "bike", "housing", "bank", "fraud", "har", "ecg", "mol")
CLOCKS = ("trials_ms", "cpu_trials_ms")
ROUNDS = 6
REPEATS = 2


def unique_object(pairs):
    """Preserve the recorded engine launch order, rejecting duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_recording(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line, parse_float=Decimal, object_pairs_hook=unique_object)
                   for line in stream]
    if not records:
        raise ValueError("empty recording")
    return records[0], records[1:]


def response_median(values, label):
    if not isinstance(values, list) or len(values) != REPEATS:
        raise ValueError(f"{label}: expected {REPEATS} response calls")
    if not all(type(value) in (int, float, Decimal) and isfinite(value) and value > 0
               for value in values):
        raise ValueError(f"{label}: expected positive finite response times")
    # Exact fractions of the recorded decimal values; no rounding or saved medians.
    return median(Fraction(value) for value in values)


def replay(host, rows):
    """Return per-dataset and aggregate comparisons of the recorded response calls."""
    if (host["rounds"] != ROUNDS or host["repeats"] != REPEATS
            or host.get("cpu_timer") != "process_time_ns"):
        raise ValueError("expected six rounds, two calls and the process CPU clock")
    cases = {}
    for row in rows:
        dataset = row["name"]
        if dataset not in DATASETS or dataset in cases or row["model"] != "extra" or row["tag"] != "":
            raise ValueError(f"unexpected or duplicate Extra Trees case: {dataset}")
        trials = row["trials"]
        if not isinstance(trials, list) or len(trials) != ROUNDS:
            raise ValueError(f"{dataset}: expected six paired rounds")
        comparisons = {engine: {"elapsed_wins": 0, "cpu_wins": 0, "cpu_ties": 0,
                                "elapsed_ties": 0, "cpu_savings": []}
                       for engine in REFERENCES}
        for index, trial in enumerate(trials):
            label = f"{dataset}/round {index + 1}"
            if not isinstance(trial, dict) or set(trial) != set(ENGINES):
                raise ValueError(f"{label}: missing or unexpected engine measurements")
            if index % 2 and tuple(trial) != tuple(reversed(trials[index - 1])):
                raise ValueError(f"{label}: expected reversed engine order within pair")
            times = {
                engine: [response_median(trial[engine]["predict"].get(clock),
                                         f"{label}/{engine}/{clock}") for clock in CLOCKS]
                for engine in ENGINES
            }
            new_elapsed, new_cpu = times["rust"]
            for reference, result in comparisons.items():
                old_elapsed, old_cpu = times[reference]
                result["elapsed_wins"] += new_elapsed < old_elapsed
                result["cpu_wins"] += new_cpu < old_cpu
                result["elapsed_ties"] += new_elapsed == old_elapsed
                result["cpu_ties"] += new_cpu == old_cpu
                result["cpu_savings"].append(100 * (1 - new_cpu / old_cpu))
        for result in comparisons.values():
            result["cpu_saving"] = median(result.pop("cpu_savings"))
        cases[dataset] = comparisons
    if set(cases) != set(DATASETS):
        raise ValueError(f"missing Extra Trees cases: {sorted(set(DATASETS) - set(cases))}")

    totals = {}
    for reference in REFERENCES:
        results = [cases[dataset][reference] for dataset in DATASETS]
        totals[reference] = {field: sum(result[field] for result in results)
                             for field in ("elapsed_wins", "cpu_wins", "elapsed_ties", "cpu_ties")}
        totals[reference]["cpu_saving"] = median(result["cpu_saving"] for result in results)
    return cases, totals


def verify_published(cases, totals):
    """Check the recomputed results against the reported response comparisons."""
    for reference, elapsed, cpu, saving in (("baseline", 42, 51, "31.01"),
                                             ("sklearn", 45, 54, "36.22")):
        result = totals[reference]
        if (result["elapsed_wins"], result["cpu_wins"]) != (elapsed, cpu):
            raise ValueError(f"{reference}: recorded wins differ from published totals")
        if round(result["cpu_saving"], 2) != Fraction(saving):
            raise ValueError(f"{reference}: recorded CPU savings differ from published median")
        bike = cases["bike"][reference]
        if (bike["elapsed_wins"], bike["cpu_wins"]) != (1, 6):
            raise ValueError(f"{reference}: Bike wins differ from published totals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    args = parser.parse_args()
    try:
        cases, totals = replay(*load_recording(args.recording))
        verify_published(cases, totals)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")

    print("Strict response wins (elapsed / CPU), six rounds per dataset")
    print(f"{'Dataset':<12}{'vs baseline':>16}{'vs sklearn':>16}")
    for dataset in DATASETS:
        cells = [f"{cases[dataset][reference]['elapsed_wins']}/6 / "
                 f"{cases[dataset][reference]['cpu_wins']}/6" for reference in REFERENCES]
        print(f"{dataset:<12}" + "".join(f"{cell:>16}" for cell in cells))
    count = len(DATASETS) * ROUNDS
    for reference, result in totals.items():
        print(f"{reference}: {result['elapsed_wins']}/{count} elapsed, "
              f"{result['cpu_wins']}/{count} CPU; "
              f"median response CPU saving {float(result['cpu_saving']):.2f}% "
              f"(ties: {result['elapsed_ties']} elapsed, {result['cpu_ties']} CPU)")
    print("Verified archived response arithmetic only. No models were fitted.")


if __name__ == "__main__":
    main()
