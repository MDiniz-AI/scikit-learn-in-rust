# Large RidgeClassifier query batches on macOS

On large row-major query batches, `RidgeClassifier` uses Accelerate to
compute the dense class scores. It reads either row-major or column-major
coefficients directly. Input and output validation, intercept addition,
and the class reduction still use the shared Rust code. Binary, small,
sparse and non-row-major queries keep the existing paths. The product
needs at least 256 rows and 2²¹ scalar multiplications. A different
addition order can affect nearly tied scores.

## Paired release-wheel comparison

The [raw trials](dense-ridge-response-paired.jsonl) use the verified
Fashion-MNIST and OGBN-Arxiv splits with four reversed-order rounds,
three timed calls per phase and one thread requested per engine on an
Apple M5 Pro. The baseline release wheel was built at `b872b275`, whose
package sources match `main` at `37cf05a8`. The candidate is `d80e85d6`.

Times below are medians of round medians in ms for previous Rust / new
Rust / scikit-learn 1.10.0. Response is public `predict` over every
holdout row. Peak RSS is the highest worker sample during a separate
fit or prediction warm-up, including the inputs, runtime and model.

| Dataset · train / query rows | Accuracy ↑ (all three) | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|---:|
| Fashion-MNIST · 60,000 / 10,000 | 0.811200 | 666.500 / 878.124 / 709.170 | 23.285 / 16.292 / 7.246 | 926.4 / 927.2 / 1,294.5 |
| OGBN-Arxiv · 90,941 / 48,603 | 0.468695 | 121.063 / 98.077 / 75.705 | 32.227 / 14.902 / 10.530 | 352.8 / 352.6 / 526.8 |

The two Rust wheels agreed on every label. The largest absolute change
across **all** signed margins was 5.33e-15 on Fashion-MNIST and zero on
Arxiv. The largest differences from scikit-learn were 7.55e-11 and
2.56e-13, respectively. Separate tests cover first-class tie breaking,
binary zero margins, both coefficient layouts and fallback predictions.

Response improved in 3/4 Fashion rounds (previous/new ratios
0.45–3.99) and 4/4 Arxiv rounds (1.80–2.67). Fashion fit was slower
in 3/4 rounds. The change runs after fit, but those clocks varied
substantially: even the reference's individual Fashion fits ranged from
273 to 1,251 ms. This prompted a longer independent repeat.

## Eight-round confirmation

The [repeat](dense-ridge-response-confirm.jsonl) used the same wheels,
runner, inputs and thread budget with five timed calls per phase.
Every label hash and maximum margin difference matched the first study.

| Dataset | Fit ms | Response ms | Peak MiB | Faster responses |
|---|---:|---:|---:|---:|
| Fashion-MNIST | 577.945 / 616.939 / 474.124 | 16.705 / 8.769 / 5.979 | 927.3 / 927.5 / 1,295.2 | 7/8 |
| OGBN-Arxiv | 65.450 / 65.683 / 57.031 | 17.681 / 9.101 / 7.364 | 353.6 / 352.2 / 528.0 | 8/8 |

Full-batch response improved **1.90× and 1.94×** by the ratio of
medians. scikit-learn remained faster. Arxiv's paired ratios ranged
from 1.34 to 2.61. Fashion's ranged from 0.39 to 50.45, including a
611 ms baseline response and a 67 ms candidate response in different
rounds. Both are retained. The direction repeated more reliably than
the size of the effect.

Fashion fit had a 6.7% higher median, yet the candidate fit faster in
6/8 paired rounds. The baseline's round medians ranged from 280 ms to
10.68 s. Arxiv fit split 4/8. Together with the first study, these
controls do not establish a consistent fit change. Peak memory differed
by at most 1.4 MiB in the repeat.

## Response phases

The separate phase probe ([before](dense-ridge-response-before.jsonl),
[after](dense-ridge-response-after.jsonl)) records the Python input conversion, the
prepacked native margin and label calls, and public `predict` for 1, 32
and all queries. It also measures an independent NumPy finite check,
matrix product and label reduction on the same queries. Those NumPy
calls describe the cost of the reference operations. These are medians
of seven calls per diagnostic, in milliseconds. They include separate
allocations and timings and should not be added together.

| Dataset · rows | Input | Native margins | Native labels | Public predict |
|---|---:|---:|---:|---:|
| Fashion · 1 | .0017 → .0017 | .0102 → .0120 | .0106 → .0112 | .0314 → .0134 |
| Fashion · 32 | .0069 → .0071 | .0363 → .0385 | .0371 → .0381 | .0512 → .0516 |
| Fashion · 10,000 | 2.726 → 1.991 | 22.838 → 5.189 | 20.436 → 5.400 | 24.722 → 7.241 |
| Arxiv · 1 | .0015 → .0015 | .0255 → .0050 | .0065 → .0055 | .0097 → .0083 |
| Arxiv · 32 | .0023 → .0018 | .0159 → .0160 | .0197 → .0196 | .0241 → .0233 |
| Arxiv · 48,603 | 2.034 → 1.591 | 95.498 → 9.180 | 92.812 → 15.589 | 83.730 → 16.222 |

With prepacked inputs, returning the full margin matrix already consumed
most of the original batch latency. The one-row and 32-row cases never
dispatch to Accelerate. Their variation, and the variation in NumPy's
own product timings, show why the paired worker timings are the basis
for the performance comparison.

## Replay

Use the [BenchAtlas v2 environment](benchatlas-v2/README.md#rerun-from-source)
and the pinned wheels. Install the baseline at `$OLD` and the candidate
in the active environment for the paired command:

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets fashion arxiv --tol 1e-4 \
  --three-way --baseline "$OLD" --old-revision b872b275 --new-revision d80e85d6 \
  --rounds 4 --repeats 3 --verify-screen docs/research/benchatlas-746357ff/screen.jsonl \
  --output target/dense-ridge-response.jsonl

python3 benchmarks/benchatlas_report.py docs/research/dense-ridge-response-paired.jsonl
python3 benchmarks/benchatlas_report.py docs/research/dense-ridge-response-confirm.jsonl
```

For the confirmation, use `--rounds 8 --repeats 5` and a fresh output path.

For the diagnostic, run the following once per installed wheel with a
different output path. It checks the complete margin and label outputs
against the NumPy calculation before timing the phases.

```sh
python benchmarks/benchatlas_ridge_response.py "$ATLAS" --output target/ridge-phases.jsonl
```
