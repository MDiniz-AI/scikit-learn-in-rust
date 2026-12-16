# Can we speed up k-NN without changing a single neighbor?

Start with the [published digits split](benchmarks/README.md): 1,437
training images, 360 held-out images, 64 pixels per row, `k=5`, uniform
Euclidean voting and seed 42. Compare the original eight-query `f64` panel
with a build that can pack exact byte values at prediction time. Both
builds must match a full sort of **every neighbor ID and distance in the
top five**, as well as the vote. Comparing accuracy alone could miss two
different neighbors with the same label.

## Which change makes the speedup disappear?

Divide all pixels by 16. Distances shrink by an exact power of two, so
the ordering, ties and votes stay the same. Now many coordinates are
fractional. The new build uses the original floating-point path. At 360
queries both variants classified **351 of 360** images correctly.

### First implementation: Apple M5 Pro

Median milliseconds per `predict` call, one thread. Ratios use **paired**
rounds; above 1 favors the new build. Brackets are 95% bootstrap intervals.

| Queries | Original | New | Original / new |
|---|---:|---:|---:|
| 1 | 0.1052 | 0.1119 | 0.98 [0.95, 1.01] |
| 32 | 0.6392 | 0.2754 | 2.20 [2.14, 2.27] |
| 360 | 7.1268 | 2.1882 | 3.19 [3.11, 3.42] |
| 4,096 | 85.7779 | 24.9966 | 3.39 [3.39, 3.47] |
| 360, divided by 16 | 7.0849 | 7.5095 | 1.00 [0.95, 1.00] |

The [paired run](profiles/digits-scan-m5.json) includes conversion, top-k
selection, voting and output allocation. At 360 raw queries, median
prediction peak RSS was **9.20 → 9.27 MiB**; growth from the phase baseline
was **0.17 → 0.20 MiB**. The 4,096-query case cycles through held-out rows
to measure throughput. It supplies no additional independent observations.

In a [separate comparison](profiles/digits-reference-m5.json) of the new
build with scikit-learn 1.10.0, all 360 labels agreed. Rust still took
**2.1753 ms** versus **1.8742 ms** in Python. A win against the old Rust
build need not be a win against another library. Both timings come from
a shared machine with variable load. Use comparisons within the same
run, not timings from different publications.

### Did it transfer to Linux?

Only at larger batch sizes. With the same integer loop on a hosted
**AMD EPYC 7763** runner, **32 queries got slower**. Keeping the row
checks and packing in the timed call matters here.

| Queries | Original ms | Byte loop ms | Original / byte loop |
|---|---:|---:|---:|
| 1 | 0.1057 | 0.1057 | 1.000 [0.999, 1.002] |
| 32 | 0.6549 | 0.7199 | 0.909 [0.904, 0.912] |
| 360 | 7.2606 | 6.1639 | 1.180 [1.178, 1.180] |
| 4,096 | 82.2126 | 67.7052 | 1.215 [1.213, 1.218] |
| 360, divided by 16 | 7.2480 | 7.2603 | 0.999 [0.997, 1.001] |

[Raw pairs](profiles/digits-scan-epyc-pilot.json) ·
[Reference run](profiles/digits-reference-epyc-pilot.json) ·
[Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49736587037)

At 360 queries prediction peak RSS was **5.45 → 5.43 MiB** and growth
**0.10 → 0.16 MiB**. The separate 360-label comparison gave **6.1515 ms**
for Rust versus **3.0033 ms** for scikit-learn, with all labels matching.
Across both hosts the input and ordered graph hashes matched in every case.
The Linux job tested merge `b81a6ad684a5bc50ea41d80c685a67df24a09e0f`
from head `bca357d` on Ubuntu 26.04 x86-64, rustc 1.100.1, with the same
Python pins and one thread each for OpenMP and OpenBLAS (NumPy 0.3.30,
SciPy 0.3.31.dev). Hosted runner thermal data was unavailable.
An [earlier attempt](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49735394277)
reused the baseline executable from a shared Cargo target and failed before
the paired run. Its reference timing is excluded.

### What changed on x86-64?

The revised scan widens groups of 16 bytes to **nonnegative** 16-bit
values, then uses SSE2 paired multiply-adds via `wide`. Each result
lane is 32 bits: even `255² + 255²` fits. The last 0–15 products use the
ordinary loop. Other architectures retain the first byte loop.

On a second Linux runner (**AMD EPYC 9V74**), the revised scan beat the
original panel even at 32 queries. The two controls bypass packing and
moved by about 1% in opposite directions.

| Queries | Original ms | Revised ms | Original / revised |
|---|---:|---:|---:|
| 1 | 0.0844 | 0.0854 | 0.988 [0.985, 0.997] |
| 32 | 0.5551 | 0.4305 | 1.292 [1.278, 1.308] |
| 360 | 6.2244 | 3.2466 | 1.921 [1.912, 1.928] |
| 4,096 | 70.4940 | 34.8112 | 2.025 [2.023, 2.033] |
| 360, divided by 16 | 6.2223 | 6.1641 | 1.009 [1.007, 1.011] |

[Raw pairs](profiles/digits-scan-9v74.json) ·
[Reference run](profiles/digits-reference-9v74.json) ·
[Linux job](https://github.com/dmoliveira/scikit-learn-in-rust/actions/runs/49739084667)

At 360 queries peak RSS was **5.51 → 5.45 MiB**, growth **0.10 → 0.16 MiB**.
The separate Rust / scikit-learn comparison was **3.2025 / 2.5052 ms**.
Again, all labels agreed. This run used merge
`d6bd61cafbee2b0dd94ab26001c94e3c47f6c401` from head `b72e873`, the same
Ubuntu, compiler and Python versions and thread limits, with OpenBLAS
selecting SkylakeX rather than Haswell. The CPU changed between jobs.
Comparing their absolute times cannot isolate the effect of the new loop.

## Why is the shortcut exact?

The [scan](../src/neighbors/search/bytes.rs) checks that **every** value in
both matrices round-trips through `u8`. There is no quantization. With
at most 1,024 features, each squared norm is bounded by `1024 × 255²`.
Even the sum of two norms fits below `2²⁷`. Thus

```text
sum((q − x)²) = sum(q²) + sum(x²) − 2 × sum(q × x)
```

is exact in `u32`, and the direct `f64` sum on the left is exact too.
Distinct integer squared distances here have roots separated by at least
`1 / (2 × sqrt(1024 × 255²))`, much larger than one `f64` spacing.
Taking square roots only for the final neighbors preserves ties.

The scan visits rows in increasing ID order. Once `k` earlier rows are
within the cutoff, a later row **at** the cutoff loses. This is the
hypothesis in [`cutoff_safe`](../proofs/Neighbors.lean). Reverse the visit
order and the rule can fail: at `k=1` and equal distances, visiting ID 1
first and skipping ID 0 would discard the winner. Tree search must retain
that boundary. The [Rust tests](../tests/byte_neighbors.rs) check full
sorting with repeated rows, tied shells, strided queries, self-exclusion
and single values just outside the byte domain. The proof concerns ranks;
it does not verify floating-point code.

Packing is limited to contiguous training matrices with at least 128 rows,
64–1,024 columns and at most 8,388,608 values. It needs at least 32
queries and `k ≤ 128`. Packed rows cost at most 8 MiB, plus 512 KiB of
shared squared norms. These buffers live for one call. Single queries,
radius searches and fractional image inputs such as pixels divided by
255 retain the existing paths.

## Reproduce

Use a clean checkout with `uv` and Rust. The [worker](../benchmarks/examples/digits_scan.rs)
uses the digits file in the pinned scikit-learn wheel. The following
commands save the original worker once, then use it after switching commits.
Choose new paths for each run. Keep the build directories separate so
Cargo cannot reuse the other checkout's library.

```sh
# At 011c6ad8d01d7cb7fa30378f3afbd7a1f8d1d96b
cargo run --locked --release --target-dir target/panel-build \
  -p sklearn-bench --example digits_scan -- \
  --save-worker target/original
# At 5a83bdd48aa031630def1733ead012cc350d032f for the original M5 run
# or b72e873d15cadca3eb9b496fef7a96b47220451c for the revised scan
cargo xtask benchmark digits --output target/digits/reference
cargo run --locked --release -p sklearn-bench --example digits_scan -- \
  --baseline target/original --threads 1 --order-seed 729 --rounds 10 \
  --repeats 7 --output target/digits/paired.json
```

The M5 run used macOS 26.4.1, rustc 1.100.1 (release, default features),
CPython 3.12.16 and NumPy 2.3.5 with Accelerate. `pmset -g therm` reported
no thermal or performance warning at the start or end. The integer loop
does not call BLAS.

Each case has ten fresh processes **per build**. Each worker profiles
memory on a warm-up, then times seven calls and keeps the median. RSS is
sampled every 0.5 ms and at the end; short peaks may be missed. Cases are
shuffled each round. The seeded order randomizes the first build in each
pair of rounds and reverses it in the second. The JSON preserves execution
order and hashes the workers, inputs, ordered edges and labels.

For each case, take the median of ten **within-round ratios**, not the
ratio of the two medians. Resample the five two-round blocks together
to keep order balanced. Enumerating all `5⁵` resamples gives this
descriptive percentile interval. Only five blocks were observed; the
interval does not cover changes in machine, data or thread count.

```python
import itertools, json
import numpy as np

with open("target/digits/paired.json") as f:
    runs = json.load(f)["runs"]
blocks = np.array(list(itertools.product(range(5), repeat=5)))
for n, scaled in [(1, False), (32, False), (360, False), (4096, False), (360, True)]:
    rows = [r for r in runs if (r["job"]["queries"], r["job"]["scaled"]) == (n, scaled)]
    assert len(rows) == 20
    assert len({r["result"]["graph_and_labels_sha256"] for r in rows}) == 1
    for i, row in enumerate(rows):
        assert row["round"] == 1 + i // 2
        assert row["build"] != rows[i ^ 1]["build"]  # paired builds
        assert row["build"] != rows[i ^ 2]["build"]  # reversed next round
    a, b = [np.array([r["result"]["predict"]["median_ms"] for r in rows
                      if r["build"] == build]) for build in ("baseline", "current")]
    ratios = (a / b).reshape(5, 2)
    samples = np.median(ratios[blocks], axis=(1, 2))
    print(n, scaled, np.median(a), np.median(b), np.median(ratios),
          np.quantile(samples, [.025, .975]))
```
