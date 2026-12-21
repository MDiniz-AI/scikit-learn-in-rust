# Four residuals, one pass through the gradient

[Explore ten cases](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=gradients#results)
· [Scores, time, memory and all ranges](ordered-tables.md)
· [Trial data](ordered-gradients.jsonl)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/701)

**Keep the binary training change.** The new wheel used less CPU in
50 of 54 fits against previous Rust across nine binary datasets. The
median saving across datasets was **12.31%**. It finished sooner in
40 of those pairs. Against scikit-learn it won only 16 on CPU and
nine on elapsed time. IEEE-CIS, the largest recurring fit CPU gap in
v7, gave the least consistent evidence of improvement.

| Binary cases · six rounds each | vs previous Rust | vs scikit-learn |
|---|---:|---:|
| Lower fit CPU | 50/54 | 16/54 |
| Shorter fit | 40/54 | 9/54 |
| Lower response CPU | 28/54 | 20/54 |
| Shorter response | 27/54 | 17/54 |
| Lower worker peak RSS | 31/54 | 31/54 |

Prediction did not change. Median paired response CPU and peak RSS
savings against previous Rust were −0.13% and 0.02% respectively.
Neither shows a consistent advantage. We kept the original training
copy. See the [seven rejected storage layouts](logistic-snapshot.md).

## Where did the time go?

The [earlier implementation](binary-logistic.md) already computed
four independent logits together for dense inputs with at least 24
features. It then visited the entire gradient once per sample. We now
reuse those four slots for the weighted residuals. For each feature,
load its running gradient, add the four contributions in sample order
and write it back once. The bias, loss and scalar tail keep their
original order.

Why not add a subtotal? Start at 1 and add 2⁵⁴, then −2⁵⁴. In float64
the first addition loses the 1 and the second produces 0. Summing the
two contributions first would preserve the 1. A regression test uses
this difference to catch a change of order.

The [native pilots](ordered-tables.md#native-objective-pilots) checked
each loss, gradient and probability against scalar evaluation. Eight
datasets used the previous wheel’s fitted parameters, up to 32,771
training rows and every query. Eight synthetic inputs covered widths
23–256. Weighted controls included zeros. Timings used unit weights.

- [Logits](ordered-logits.jsonl): `methods` gives the number of rows and
  variant. Mode 0 is the original loop, 1 bounds every row by the slope
  count first, 2 reads adjacent feature pairs and 3 reads four features
  at a time. All preserve feature order. None of the seven alternatives
  beat the four-row original at the median on the IEEE-CIS objective.
- [Gradients](ordered-slopes.jsonl): fixed four-row logits. Modes 0–5
  are the original, four ordered residuals per feature, two at a time,
  a separate pass per row, eight-feature tiles and a control with
  inlined sample updates. Mode 1 won all 48 real-data pairs. On IEEE-CIS
  it saved 10.88–16.32% per objective evaluation.

Each pilot call records `[objective, round, method index, loops, elapsed ns]`.
The last field contains three times for the specified number of loops.
We compared the median per evaluation within each round. These probes
exclude the rest of the solver and Python binding.

## What repeated?

The first [six rounds](ordered-tables.md#ten-fresh-worker-comparisons)
used 180 fresh workers. The [independent recheck](ordered-recheck.jsonl)
used 72 more. Each worker took one warm-up for memory and two timed
calls per phase. Response means one `predict_proba` over the whole test
set. A percentage is the median of `100 × (1 − new / previous)` within
rounds, so it need not equal the ratio of the two time medians.

| Fit CPU saved vs previous Rust | First six | Next six | Twelve fits on resident inputs |
|---|---:|---:|---:|
| IEEE-CIS | 10.43% · 4/6 | −3.72% · 2/6 | 12.80% · 9/12 |
| Fraud | 13.38% · 6/6 | 9.96% · 6/6 | 10.71% · 12/12 |
| HAR · multiclass control | −10.34% · 1/6 | −2.15% · 2/6 | −1.21% · 5/12 |

**IEEE-CIS** split the fresh pairs evenly. On the first run Rust took
108 solver steps versus 100 for scikit-learn, scoring 0.768767 versus
0.770620 ROC AUC. The arithmetic change preserves this difference.
The [chronological selection experiment](fraud-selection.md) evaluates
a different penalty and its log-loss tradeoff.

**Fraud** used less training CPU in every pair against previous Rust.
Elapsed waits varied: the new wheel’s median response was 14.598 ms
on the first run but only 1.924 ms of process CPU. On the recheck
it took 0.971 ms elapsed and 1.013 ms of CPU.

**HAR** uses a separate multiclass path. It lost nine of twelve fresh
fit CPU pairs. To check this result with less time between engines, we
kept the data in three interpreters and timed [one newly constructed
fit per turn](ordered-refits.jsonl). The paired HAR CPU difference ranged
from a 26.14% increase to a 19.12% decrease. We cannot rule out a small
regression. Scikit-learn won all 36 of these fit pairs on both clocks.

Separately, with [fitted models kept in memory](ordered-resident.jsonl),
nine responses per turn gave a 3–3 CPU split against previous Rust on
each of IEEE-CIS, Fraud and HAR. Scikit-learn won all 18 of those CPU
pairs. The tiny Cancer control has a median CPU time of just 4 µs in
both Rust builds, only four clock ticks.

## Correctness and inputs

Both releases reproduced **879,182 probabilities on 433,697 queries**,
including HAR. All three engines reproduced their [v7](benchatlas-v7)
outputs and stopping counts without warnings. The [tables](ordered-tables.md)
include the primary scores, log losses and iterations. At six decimals
Rust scored above scikit-learn on four binary tasks, tied on one and
scored below it on four.

The separate state check covered 551 synthetic fits, 176 explicit-fold
CV searches and all ten real fits. All 2,538,984 checked floating-point
values matched byte for byte, as did labels, solver diagnostics and
warning sequences. Cases included widths around 24, C and Fortran order,
strided and CSR inputs, zero-weight rows with maximum finite features,
class weights, warm starts, masked folds and pickle round trips. The
596 early-stop warnings came from deliberately short synthetic fits.

We kept the recorded splits and training-only transformations. In
particular, IEEE-CIS and Fraud use later transactions for testing,
Olist respects delivery cutoffs, and HAR uses different participants.
Bank has five test rows matching training features. Each row’s `source`
records its split and provenance. Published files contain checksums and
aggregate measurements.

## Reproduce

Use the [v7 environment](benchatlas-v7/README.md#measure-the-wheels),
one thread per engine, and release wheels built at
[`be936191`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/be936191155f9f702bde286d1de95f4dcc805da7)
and [`d9dba713`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/d9dba713b553a13db6458354b87ef6d948695953).
Both have identical Python sources. Set `OLD`, `NEW` and `ATLAS` to
absolute paths. Use the latter checkout for the two recordings below.
The recorder reverses each adjacent pair of rounds. For the independent recheck, change
the dataset list to `har ieee fraud cancer` and use a new output path.

```sh
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets ieee porto santander adult fraud cancer bank credit olist har \
  --models linear --tol 1e-4 --three-way --check-bytecode --rounds 6 --repeats 2 \
  --baseline "$OLD" --old-revision be936191155f9f702bde286d1de95f4dcc805da7 \
  --new-revision d9dba713b553a13db6458354b87ef6d948695953 \
  --verify-screen docs/research/benchatlas-v7/screen.jsonl --output target/ordered.jsonl
python -B benchmarks/benchatlas_responses.py "$ATLAS" target/ordered.jsonl \
  --baseline "$OLD" --datasets har ieee fraud cancer --repeats 9 \
  --output target/responses.jsonl
```

For the fitting check use the [refit runner](https://github.com/dmoliveira/scikit-learn-in-rust/blob/0c621dbb10abaa41c27bb8d1d73174a12931f0f3/benchmarks/benchatlas_responses.py)
with the same wheels and the first recording. It performs one warm-up
fit per worker and two passes through the recorded orders. Class, iteration
and probability checks follow each fit, outside the interval.

```sh
python -B benchmarks/benchatlas_responses.py "$ATLAS" target/ordered.jsonl \
  --baseline "$OLD" --datasets ieee har fraud --refit-passes 2 \
  --output target/refits.jsonl
```

To regenerate the [primary study](ordered-gradients.jsonl) offline:

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/ordered-gradients.jsonl \
  --csv ordered.csv > ordered.md
```

CSV SHA-256: `c1547916bdac17c9510964e3807d7b4a1d648a190cdcc71cada48c34eb9e668a`.
[Recording hashes](ordered-tables.md#files-and-sha-256) include the pilots,
the independent recheck and both small command checks.
