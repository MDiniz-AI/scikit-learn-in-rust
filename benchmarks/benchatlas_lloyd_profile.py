"""Compare phases from two release unit-test executables containing the Lloyd profile."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess

from workload_curve import cpu_name, engine_orders


def profile(executable, iterations, updates):
    test = ("profile_unit_updates" if updates else
            "profile_lloyd_iterations" if iterations else "profile_dense_lloyd")
    out = subprocess.check_output(
        [str(executable), test, "--ignored", "--nocapture", "--test-threads=1"],
        text=True, timeout=60,
    )
    # The first line can include the Rust test harness's progress prefix.
    rows = [json.loads(line[line.index('{"rows":'):])
            for line in out.splitlines() if '{"rows":' in line]
    if iterations:
        keys = [(r["features"], r["separation"], r["rows"], r["centers"]) for r in rows]
        expected = [(p, s, 2048, 10) for p in (32, 128, 784) for s in (0., 0.3, 2.)]
    else:
        keys = [(r["features"], r["centers"], r["rows"]) for r in rows]
        expected = ([(32, 10, 60000), (64, 10, 1797), (128, 10, 8192), (784, 10, 4096)]
                    if updates else [(p, k, 4096) for p in (32, 784) for k in range(7, 11)])
    if keys != expected:
        raise ValueError("the test executable did not return all Lloyd cases")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--iterations", action="store_true",
                       help="time full Lloyd runs on clusters with three degrees of overlap")
    phase.add_argument("--updates", action="store_true",
                       help="time full-batch center updates without sample weights")
    args = parser.parse_args()
    binaries = dict(old=args.old.resolve(), new=args.new.resolve())
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()}
    if digests["old"] == digests["new"]:
        parser.error("supply the release test executables from two different builds")
    with args.output.open("x") as out:
        print(json.dumps(dict(cpu=cpu_name(), host=platform.platform(), threads=1,
                              rounds=4, repeats=5, test_sha256=digests)), file=out)
        for order in engine_orders(binaries, 4, random.Random(596), True):
            trial = {e: profile(binaries[e], args.iterations, args.updates) for e in order}
            if args.iterations:
                for old, new in zip(trial["old"], trial["new"]):
                    if (old["steps"], old["inertia"]) != (new["steps"], new["inertia"]):
                        raise ValueError("Lloyd steps or inertia changed")
            print(json.dumps(trial, allow_nan=False), file=out, flush=True)
