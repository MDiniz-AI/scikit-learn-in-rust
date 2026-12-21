# Resume a frozen BenchAtlas run

A long three-engine run can stop after saving complete case rows. Opt in
at the start with `--resumable` to record the independently prepared
selection, options and Rust worker identities alongside the environment
and runner digest. It requires a local BenchAtlas checkout, both Rust
revision labels, a baseline installation, `--three-way` and
`--verify-screen` containing every selected case.

For a concrete example, use the [published v8 screen](benchatlas-v8/README.md)
as the frozen reference. Follow its environment and build instructions
for the release wheels at the revisions below. Set `ATLAS` to the local
verified dataset checkout and `OLD` and `NEW` to the absolute paths of the
separate installed baseline and candidate wheels. The candidate must be
on `PYTHONPATH`; compile both wrappers with checked source hashes.
Use the same Python environment for every command.

```sh
FROZEN=docs/research/benchatlas-v8/screen.jsonl
OLD_REVISION=fdfa44132d8e16ef243500d90043070a6d5f2d42
NEW_REVISION=164035a9ec2fdfcbc6fab03e30f535e1496f9d63
python3 -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
```

The frozen v8 recording is a reference, not a resumable prefix. Use the
resume-capable runner below, not the published pinned recorder, and
keep the complete selection, rounds, repeats and comparison settings
fixed for the final replay.

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python3 -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --baseline "$OLD" --three-way --verify-screen "$FROZEN" \
  --old-revision "$OLD_REVISION" --new-revision "$NEW_REVISION" \
  --rounds 1 --repeats 2 --check-ridge --check-bytecode \
  --resumable --output interrupted.jsonl
```

If the run stops, keep that file unchanged. Reuse exactly the same
runner checkout, environment, installations, datasets and options. Replace
`--resumable` with `--resume-from` and choose a new output path:

```sh
PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}" python3 -B benchmarks/benchatlas.py "$ATLAS" \
  --suite local --tol 1e-4 --baseline "$OLD" --three-way --verify-screen "$FROZEN" \
  --old-revision "$OLD_REVISION" --new-revision "$NEW_REVISION" \
  --rounds 1 --repeats 2 --check-ridge --check-bytecode \
  --resume-from interrupted.jsonl --output completed.jsonl
```

Preflight prepares and checks the current case inputs one case at a time
and probes the two Rust installation identities without fitting models.
It verifies the exact runner digest (not just the version), full expected
header, frozen screen digest, case order, options, builds and all completed
rows. It then opens the destination exclusively, copies the validated
prefix bytes and advances the seeded execution order past those saved rows.
Only missing cases launch measured workers. The initial opt-in also checks
the frozen inputs before creating the file. This extra preparation costs
time but avoids discovering changed inputs only after measuring new cases.

A header-only prefix starts at the first case; a complete prefix is copied
without any measured workers. An existing destination, including one made
by a competing process during preflight, is never overwritten. A truncated
row, a mismatched build or runner or a non-prefix selection is an error,
not a request to repair the original file. Older recordings without the
opt-in header are not migratable even if the benchmark version number
matches. Historical v7 recordings remain usable with the offline validator.
The special Taxi extension of the original 35-dataset screen is not eligible
for resume unless Taxi is already recorded in the supplied frozen screen.

For a full matched screen, verify the final recording and export a fresh
report:

```sh
python3 -S benchmarks/benchatlas_report.py completed.jsonl \
  --verify-replay "$FROZEN" --csv completed.csv > completed.md
```

Keep both the source and destination and note the interruption in the
study report (last complete case, prefix SHA-256 and reason for stopping).
Do not claim this checks the physical load or timing reproducibility of a
new host; it checks the recorded provenance and control results. The
complete-replay report itself requires the reference settings and complete
case coverage to match.

## Offline interruption checks

```sh
python3 -S -B -m unittest discover -s benchmarks -p 'test_benchatlas_resume*.py'
python3 -B -m unittest discover -s benchmarks -p 'test_benchatlas_resume*.py'
```

The standard-library tests use deterministic synthetic worker calls with
interruption after a completed case and every cut point, including zero
and all cases. The second command also exercises the CLI coordinator with
stub workers when its normal Python dependencies are installed. These
checks do not require the actual datasets, Rust wheel or a timed model fit.
The previously published pinned recordings remain unchanged.
