# Dense logistic regression: score four rows across classes

[Explore CoverType](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=softmax&case=cover-linear#results)
· [HAR versus scikit-learn](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=softmax&case=har-linear&vs=sklearn#results)
· [Raw trials](softmax-tiles.jsonl)
· [Question and controls](https://github.com/dmoliveira/scikit-learn-in-rust/issues/636)

New Rust trained and returned probabilities faster than previous Rust in
all six rounds on each dataset. The largest change was on Forest CoverType:
median training time fell from **17.67 to 11.76 seconds**. Against
scikit-learn, each won three training rounds. Scikit-learn answered faster
in five rounds and won every timing on Human Activity Recognition (HAR).

## Two holdouts

Each triple is **previous Rust / new Rust / scikit-learn**. Times are
medians of six round medians. Response covers every query and class.
Peak memory is the highest worker RSS sampled in either phase across
the six rounds, including inputs and the Python runtime.

| Dataset · train / query × features | Fit ms | Response ms | Peak MiB |
|---|---:|---:|---:|
| CoverType · 464,809 / 116,203 × 54 | 17,670.172 / 11,758.509 / 15,092.776 | 24.041 / 12.565 / 12.005 | 572.6 / 576.0 / 437.7 |
| HAR · 7,352 / 2,947 × 561 | 1,096.843 / 783.930 / 302.987 | 2.564 / 1.714 / 0.878 | 152.6 / 156.8 / 167.4 |

The Rust builds returned the same **831,103 probabilities**. All three
engines reproduced their respective [v4](benchatlas-v4/README.md) outputs.
Below, each pair is **Rust / scikit-learn**. CoverType accuracy favors Rust
by 0.000121, while macro F1 (0.530213 / 0.531089) and log loss favor
scikit-learn. The largest absolute probability differences were 0.0738 on
CoverType and 0.3845 on HAR. Similar aggregate scores can hide different
levels of confidence on individual examples.

| Dataset | Primary score ↑ | Log loss ↓ | Steps |
|---|---:|---:|---:|
| CoverType | Accuracy 0.723579 / 0.723458 | 0.631277 / 0.631170 | 188 / 227 |
| HAR | Macro F1 0.954473 / 0.954675 | 0.139629 / 0.138981 | 123 / 111 |

### How much did the timings move?

CoverType fits ranged from 9.10 to 18.19 seconds for new Rust and from
8.84 to 20.20 seconds for scikit-learn. Pairing matters at this spread.
The savings below use the median of `1 − new / previous` within rounds.
The ranges give the smallest and largest **previous / new** ratios.

| Dataset | Paired fit savings | Paired response savings | Rust wins vs scikit-learn · fit / response / RSS |
|---|---:|---:|---:|
| CoverType | 24.0% (1.09–1.96×) | 37.9% (1.04–2.12×) | 3 / 1 / 0 of 6 |
| HAR | 28.3% (1.21–2.02×) | 38.0% (1.14–1.97×) | 0 / 0 / 6 of 6 |

Peak RSS rose by 3.4 MiB on CoverType and 4.3 MiB on HAR versus previous
Rust. The increases were already visible during fit. On CoverType the
median additional RSS during response was 54.6 MiB for both Rust builds.
The binding owns a dense copy while scoring outside the interpreter.
[Query memory](https://github.com/dmoliveira/scikit-learn-in-rust/issues/640)
is a separate experiment.

## Why separate scoring from the loss?

The [earlier loop](dense-logistic-batches.md) already processed four
training rows together. On this arm64 build the compiler multiplied
pairs of coefficients but added them to scores individually. Giving the
four-row dot products their own function let the compiler add independent
**classes** in parallel. Each score still adds features in order. Each
gradient still adds samples in order. With six classes, the new inner
loop uses twelve two-lane additions per feature. Seven classes require
four more scalar additions, one per row.

The fitted model stores one row per class. For large enough dense queries,
prediction transposes the slopes once and reuses the training kernel.
It handles 3–8 classes, at least 64 rows and at most 8,192 coefficients
(64 KiB). An [early version](softmax-tiles-rejected.jsonl) also packed
short inputs. On 1,027 rows with 13 features and three classes its median
paired probability time rose 8.6%. The final version keeps the existing
path below 24 features. The short control split three rounds each way.

The [native profile](../../tests/softmax_profile.rs) trains on deterministic
weighted inputs for six solver steps. It checks coefficients, intercepts,
loss, gradient norm, steps and full probabilities against column-major
scalar controls. The [final trials](softmax-tiles-phases.jsonl) give these
median paired time savings. The nine-class fallback changed little.

| Rows × features × classes | Fit | Decision scores | Probabilities |
|---|---:|---:|---:|
| 1,027 × 13 × 3 | 16.5% | 11.1% | 8.4% |
| 4,097 × 54 × 4 | 32.6% | 36.5% | 22.5% |
| 4,097 × 54 × 5 | 18.0% | 24.5% | 7.9% |
| 2,051 × 561 × 6 | 30.3% | 43.6% | 36.3% |
| 8,195 × 54 × 7 | 21.3% | 36.4% | 19.9% |
| 4,097 × 54 × 8 | 25.6% | 41.6% | 18.5% |
| 4,097 × 54 × 9 | 2.4% | −1.0% | −0.5% |

## Reproduce

Use separate default-feature release wheels at `66cd9b51` and `a775c36b`,
with the latter installed in the active environment and the former in
`$PREVIOUS`. Run from `a775c36b` for the recorded runner. Both use L2,
unit penalty, an intercept, `tol=1e-4` and `max_iter=500`. Standardize on
training rows only. HAR uses the supplied participant split, CoverType
the supplied stratified 80/20 split. The runner checks both splits and
their labels against the [v3 recording](benchatlas-v3/screen.jsonl).

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets har cover --models linear \
  --tol 1e-4 --three-way --baseline "$PREVIOUS" --rounds 6 --repeats 2 \
  --old-revision 66cd9b51909798451890e42ff91f0d57c58b7b59 \
  --new-revision a775c36b27490a17e51a76ad1f6314d4fc5fa3c9 \
  --verify-screen docs/research/benchatlas-v3/screen.jsonl --output softmax.jsonl
python benchmarks/benchatlas_report.py softmax.jsonl --csv softmax.csv
RAYON_NUM_THREADS=1 cargo test --locked --release --test softmax_profile -- --ignored --nocapture
```

The native comparison uses the same profile at `bab9e8dd` and `a775c36b`,
five timed calls after warm-up and six alternating rounds. The rejected
version used the same scoring code without the 24-feature prediction gate.
For the public Python measurements, each engine ran in a fresh process in
each round, reversing order in adjacent rounds. The runner requested one
thread per engine and sampled RSS during a separate warm-up. All 36 workers
completed without warnings (144 timed calls). Apple M5 Pro, macOS 26.4.1,
Python 3.12.16, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.10.0, rustc 1.100.1.
