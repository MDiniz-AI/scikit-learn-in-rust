# Reuse dense multinomial logistic coefficients across rows

The dense likelihood and gradient can share slopes across four training
rows. Prediction shares each coefficient across eight queries. Each
logit still adds features in order, and each gradient still adds samples
in order. Sparse and strided inputs retain their existing path.
The fit covers the three- to eight-class designs for which the class loops
can be specialized.

## Paired HAR result

[Four reversed-order rounds](dense-logistic-har.jsonl), two timed calls
per phase, release wheels at `e2b1b4cf` and `b872b275`, and a one-thread
budget on an Apple M5 Pro. The split and worker inputs match the
[original BenchAtlas screen](benchatlas-746357ff/README.md).

| Metric | Previous Rust | Batched Rust | scikit-learn 1.10.0 |
|---|---:|---:|---:|
| Macro F1 ↑ | .954473 | .954473 | .954675 |
| Log loss ↓ | .139629 | .139629 | .138981 |
| Fit, ms ↓ | 4,519.36 | 1,543.12 | 399.35 |
| Response, ms ↓ | 12.27 | 4.12 | 1.22 |
| Peak worker RSS, MiB ↓ | 151.5 | 151.2 | 167.0 |

Fit improved **2.93×** and response **2.98×** by the round medians.
Individual fit ratios were 2.14×–3.25×; response ratios were
1.61×–4.22×. The Rust probability matrices were byte-identical and both
fits took 123 iterations. Weighted and strided controls also matched,
including zero weights and a partial final block.

## Replay

The [recorded BenchAtlas runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/a6061a71cf60e601c82bd15afcad27a843e848d0/benchmarks)
uses [the same environment requirements](benchatlas-746357ff/README.md#measure-again).
Install the candidate in the active environment and the previous
release wheel in `$OLD`.

```sh
python benchmarks/benchatlas.py "$ATLAS" --datasets har --models linear \
  --tol 1e-4 --three-way --baseline "$OLD" --rounds 4 --repeats 2 \
  --output target/har-logistic.jsonl
```

Render the checked-in recording with:

```sh
python3 benchmarks/benchatlas_report.py docs/research/dense-logistic-har.jsonl \
  --old e2b1b4cf --new b872b275
```
