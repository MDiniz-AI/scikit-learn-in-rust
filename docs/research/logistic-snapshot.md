# Why logistic training still copies the dense matrix

[Native trials](logistic-snapshot-pilots.jsonl) · [Training memory issue](https://github.com/dmoliveira/scikit-learn-in-rust/issues/659) · [Query memory](logistic-query.md)

**Keep the dense training copy.** Sharing repeated parts of rows cut the
number of values to store, but reading them back slowed training. All
seven designs failed at least one performance check. None reached a
release-wheel memory comparison, so the trials establish no RSS saving.

The Python binding needs an owned input while the GIL is released.
Copying CoverType’s 464,809 × 54 training matrix takes 191.5 MiB of
float64 storage. Among 8,192 sampled rows, the last 44 columns had only
72 distinct combinations. A dictionary could store each combination
once, leaving ten ordinary features and one index per row. That idea
helps much less on Santander, where every column had over 256 values
in the sample. Its [v6 peak](benchatlas-v6/README.md#where-does-scikit-learn-still-lead)
was 199 MiB above scikit-learn’s.

## What failed on real inputs?

For each round, divide the candidate’s median fit time by the dense
control’s and subtract one. The table reports the median of those four
changes. **Positive means slower.** Fit includes preparing the copy.
Porto exercised the dense fallback.

| Layout | CoverType | IEEE-CIS | Home Credit | Porto |
|---|---:|---:|---:|---:|
| Reconstruct row chunks (`chunks`) | +12.06% | +55.28% | +54.31% | +6.26% |
| Read two slices per row (`direct`) | +4.69% | +13.10% | +34.41% | −3.86% |
| Identify repeated slices with bits (`mask`) | +0.25% | +7.83% | +35.04% | −7.46% |
| Accumulate four residuals in order (`paired-quartet`) | +35.01% | +7.19% | +0.89% | +2.39% |

The first three pilots selected the path in the same binary. From
`paired-quartet` onward the control was a separate unmodified build.
The first three capped CoverType at 12 steps and IEEE at 20. The
separate builds allowed 20 steps on CoverType, 10 on HAR and 500 on
binary problems. Each percentage compares two runs with the same budget.

Host load varied. On a second run, the four-residual layout finished
sooner on IEEE in all four rounds but used more CPU in every one.
Whole-process CPU rose in all 12 comparisons on the three compressed
inputs: +12.41% on CoverType, +2.60% on IEEE and +7.36% on Home Credit
at the paired medians. The dense controls ranged from −1.13% to +0.42%.

## Why a faster CoverType fit was insufficient

Padding seven classes to eight arithmetic lanes cut CoverType’s elapsed
time by 14.46% and CPU by 5.46% at the paired medians. We then varied
the number of classes and the width of the repeated part. All three
multiclass designs had to preserve feature order in the logits and
sample order in the gradient.

| Features / shared / classes | Padded lanes | Separate slices | Four-row buffer |
|---|---:|---:|---:|
| 54 / 44 / 3 | +2.61% | +48.82% | −6.82% |
| 54 / 44 / 4 | −15.09% | +20.10% | −6.59% |
| 54 / 44 / 5 | +10.13% | +29.14% | +7.25% |
| 54 / 44 / 6 | −15.72% | +22.95% | +6.39% |
| 54 / 44 / 7 | +18.43% | +35.16% | +5.93% |
| 54 / 44 / 8 | +3.29% | +28.02% | +5.78% |
| 28 / 16 / 7 | +3.16% | +22.43% | +4.79% |
| 96 / 64 / 7 | +19.06% | +31.37% | +8.53% |

These are **whole-process CPU** changes. Separate slices lost all 32
comparisons. Expanding into one reusable buffer lost all 24 comparisons
with five to eight classes. A small buffer did not remove the cost of
reconstructing the features on each pass.

## Audit the decision

The 10 recordings cover 58 layout/input combinations, each with four
alternating-order rounds. Each of the 464 single-threaded release
processes ran a warm-up and two timed fits on an Apple M5 Pro. CPU,
where recorded, covers startup, input, all three fits, one probability
response and output. It is broader than the per-call CPU intervals in
BenchAtlas v6. No Python estimator or scikit-learn timing is in this study.

The real inputs use the frozen [v5 training and query hashes](benchatlas-v5/screen.jsonl).
For the synthetic controls, `p` is the width, `c` the class count,
`h` the unshared width and `n = floor(2²² / p) + 3`. Each design used
128 queries, eight optimizer steps and NumPy `default_rng(659 + c + p)`.
The prefix was Gaussian. Rows drew from 53 two-level patterns for the
suffix. The earlier `even-layout` trial included a third level, so it
does not test the intended two-level representation. The table uses
the `*-repeat` trials only.

Each case has one common output digest. The runner rejected a mismatch
in coefficients, intercepts, loss, gradient norm, iteration count or
any probability. Each timing pair gives copy time and elapsed time
**including** the copy, in milliseconds. The rejected kernels are not
part of the library. To recompute the CPU table from the archived trials:

```python
import json
from pathlib import Path
from statistics import median

path = Path("docs/research/logistic-snapshot-pilots.jsonl")
for study in map(json.loads, path.read_text().splitlines()):
    name = study["pilot"]
    if not name.endswith("-repeat"):
        continue
    layout = name.removesuffix("-repeat")
    for case in study["cases"]:
        changes = [100 * (t[layout]["cpu"] / t["reference"]["cpu"] - 1)
                   for t in case["trials"]]
        print(layout, case["p"], case["p"] - case["h"], case["c"],
              f"{median(changes):+.2f}%", "slower rounds:", sum(x > 0 for x in changes))
```
