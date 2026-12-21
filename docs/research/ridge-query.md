# How much memory does RidgeClassifier need to answer a batch?

[Explore Fashion-MNIST](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=widecheck&case=fashion-ridge_class&vs=sklearn#results)
· [Study design](https://github.com/dmoliveira/scikit-learn-in-rust/issues/682)
· [Earlier matrix product study](dense-ridge-response.md)

**Block wide inputs only.** For 10,000 Fashion-MNIST images, the
median increase in resident memory during prediction fell from
60.16 to 0.29 MiB in the confirmation run. Peak worker memory fell in
all 12 fresh comparisons. Rust spent less CPU time predicting in 10
of 12. Scikit-learn still answered faster in all six confirmation
rounds and used just 0.05 MiB above its starting query memory.

The two narrower datasets, CIFAR-10 and OGBN-Arxiv, keep one native
call. Earlier attempts to split them saved memory on CIFAR but
sometimes slowed it down or raised the Arxiv peak. All three engines
agreed on all 68,603 labels. The two Rust wrappers used the **same
release extension** throughout. The [first-maximum study](first-maximum.md)
changes native scoring separately.

## What the confirmation measured

Triples are **unsplit Rust / wide blocks / scikit-learn 1.10.0**.
Times are in ms per public call, including the handoff to Rust. Each
is the median of six round medians. Peak RSS is the largest worker
sample over the fit and query warm-ups, in MiB. The query increase
is the median of each worker's query peak less its own starting RSS.
Previously allocated pages can be reused. A small increase does not
tell us how many bytes were copied.

| Dataset | Train / test | Accuracy ↑, all three | Fit | Predict | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Fashion | 60,000 / 10,000 | 0.811200 | 178.279 / 177.544 / 254.274 | 4.346 / 3.798 / 3.519 | 921.7 / 860.5 / 1292.5 |
| CIFAR | 50,000 / 10,000 | 0.407100 | 18.542 / 17.268 / 32.527 | 1.188 / 1.109 / 0.979 | 246.5 / 247.1 / 369.3 |
| Arxiv | 90,941 / 48,603 | 0.468695 | 27.808 / 26.653 / 58.331 | 10.592 / 9.865 / 7.561 | 323.7 / 326.6 / 526.9 |

| Dataset | Fit CPU | Predict CPU | Query increase · MiB |
|---|---:|---:|---:|
| Fashion | 177.959 / 177.245 / 250.266 | 4.347 / 3.818 / 3.467 | 60.16 / 0.29 / 0.05 |
| CIFAR | 18.447 / 17.250 / 32.518 | 1.183 / 1.111 / 0.980 | 14.94 / 14.95 / 0.06 |
| Arxiv | 27.578 / 26.550 / 56.745 | 10.590 / 9.880 / 7.348 | 0.23 / 0.23 / 0.05 |

We used `RidgeClassifier(alpha=1)` on one Apple M5 Pro with one
thread. Fashion uses 784 pixels. CIFAR uses 192 features from averaging
each image into an 8 × 8 RGB grid. Both use the official test images.
Arxiv uses the supplied time split and 128 node features, without
the validation nodes or citation edges. Each fresh study records
the split, source, input and target hashes and estimator settings.

## Why a straight split can change the answer

`RidgeClassifier` computes a signed margin for two classes and one
score per class otherwise. In a multiclass tie, the first class wins.
On macOS, a large row-major input can use Accelerate to multiply
the queries by the coefficients. A short final block may take a
different route through the product. Rounding differences matter
when two scores are almost equal.

For a test with 3,587 rows and 784 columns, a 4 MiB limit gives
668 rows per block, leaving 247 in the last one. That falls below
the 256-row threshold. On the Apple M5 Pro the largest score change
was just `2.00e-15`, yet **97 predictions changed**. The test projects
rows onto the boundary between the two highest scores on purpose.
This is a test of rounding, not an estimate of how often labels
change on real data.

Ridge now shares the logistic classifier’s query loop. For dense,
row-major inputs with **at least 256 columns**, Ridge rounds the
block length up to a multiple of 256 rows and joins a short tail
to the preceding block. Multiclass blocks must each have at least
2²¹ scalar multiplications. The starting size is 4 MiB of float64 input
for four or more classes, 8 MiB for three. The binary product uses
the ordinary dense path. These sizes describe the input before alignment
and joining the tail. They are not limits on peak RSS.

For Fashion that makes twelve 768-row calls and one 784-row call.
Inputs too short for two blocks, non-contiguous or column-major
arrays, oversized matrices and sparse queries keep one call. Each native
call owns its input before releasing the Python interpreter.

On 26 shape and layout controls, all 1,400,929 labels and 6,863,788
margins matched the unsplit call. These include exact and near ties,
binary through 50 classes, the 255/256-column boundary and float32
inputs. On the three holdouts, all 2,144,120 margins matched between
Rust wrappers. The largest absolute difference from scikit-learn was
6.65 × 10⁻¹¹. The [regression tests](../../tests/test_ridge.py)
also check restored binary labels and a NaN in the last block.

## Did the response improvement repeat?

For each round take `100 × (1 − new / reference)` on the medians of
the timed calls. The entries show the median percentage, range and
strict wins. A negative value means slower. Each pair of rounds
reverses engine order. The [first run](ridge-query-wide.jsonl) and
[repeat](ridge-query-wide-confirm.jsonl) each used 54 fresh workers
and three measured fits and predictions apiece. The [resident run](ridge-query-wide-resident.jsonl)
kept the models and inputs in memory, replayed the same order, and
made one warm-up and nine timed predictions per turn.

| Prediction | Elapsed vs unsplit | CPU vs unsplit | CPU vs scikit-learn |
|---|---:|---:|---:|
| First · Fashion | 28.65% (−30.64 to 45.32) · 5/6 | 26.20% (−25.76 to 43.38) · 5/6 | 2.99% (−61.82 to 28.59) · 3/6 |
| First · CIFAR | 3.64% (−25.60 to 37.13) · 3/6 | 3.84% (−31.23 to 37.13) · 3/6 | −24.38% (−116.31 to 29.10) · 2/6 |
| First · Arxiv | 1.25% (−29.09 to 26.81) · 3/6 | −1.08% (−12.11 to 10.68) · 3/6 | −29.64% (−112.19 to −21.85) · 0/6 |
| Repeat · Fashion | 12.45% (−0.70 to 43.74) · 5/6 | 12.13% (−1.00 to 39.81) · 5/6 | −11.27% (−14.27 to −5.41) · 0/6 |
| Repeat · CIFAR | 4.70% (−21.71 to 19.80) · 5/6 | 3.97% (−19.68 to 17.65) · 5/6 | −16.86% (−33.10 to −3.66) · 0/6 |
| Repeat · Arxiv | 3.28% (−9.29 to 15.94) · 4/6 | 2.79% (−9.28 to 16.23) · 4/6 | −44.84% (−54.26 to −10.56) · 0/6 |
| Resident · Fashion | 7.34% (−4.81 to 20.45) · 5/6 | 7.73% (−6.11 to 18.65) · 5/6 | −25.53% (−42.41 to −8.52) · 0/6 |
| Resident · CIFAR | −0.90% (−13.04 to 9.30) · 3/6 | −1.04% (−12.57 to 7.41) · 3/6 | −19.56% (−41.16 to −5.34) · 0/6 |
| Resident · Arxiv | −1.90% (−5.55 to 2.68) · 1/6 | −1.76% (−4.75 to 2.26) · 1/6 | −43.23% (−45.58 to −41.25) · 0/6 |

The resident Arxiv control lost five pairs, by 1.76% at the median.
That result did not repeat across the two fresh comparisons. The
training code was identical. We draw no performance conclusion for
the narrow inputs or training.

## Why stop at wide inputs?

All four policies kept the matrix product eligible and joined short
tails. A–C also split narrow inputs.

| Policy | Target before alignment | Recordings |
|---|---|---|
| A · `2682fd89` | 4 MiB of input, doubled for three classes | [First](ridge-query-first.jsonl) |
| B · `2f22d549` | 2 MiB of input and scores, subject to the product minimum | [First](ridge-query.jsonl) · [Repeat](ridge-query-confirm.jsonl) · [Resident](ridge-query-resident.jsonl) |
| C · `a11b8ea4` | 2²² multiplications for multiclass blocks | [First](ridge-query-products.jsonl) · [Repeat](ridge-query-products-confirm.jsonl) · [Resident](ridge-query-products-resident.jsonl) |
| D · `4f41e557` | A on wide inputs only | [First](ridge-query-wide.jsonl) · [Repeat](ridge-query-wide-confirm.jsonl) · [Resident](ridge-query-wide-resident.jsonl) |

Each cell gives the median paired saving and win count against unsplit
Rust. Peak compares each worker's maximum over **both** phases. A
negative saving here means more memory.

| Fresh workers | Fashion CPU | CIFAR CPU | Arxiv CPU | Fashion peak | CIFAR peak | Arxiv peak |
|---|---:|---:|---:|---:|---:|---:|
| A · first | 21.43% · 6/6 | −11.00% · 1/6 | 12.44% · 4/6 | 6.52% · 6/6 | 1.45% · 6/6 | −4.23% · 0/6 |
| B · first | 5.32% · 5/6 | 7.16% · 4/6 | 7.44% · 5/6 | 6.59% · 6/6 | 6.22% · 6/6 | −0.22% · 1/6 |
| B · repeat | 14.13% · 6/6 | −4.18% · 2/6 | 5.70% · 5/6 | 6.51% · 6/6 | 5.85% · 6/6 | −0.69% · 0/6 |
| C · first | 10.83% · 5/6 | 0.59% · 3/6 | 12.78% · 4/6 | 6.53% · 6/6 | 4.08% · 6/6 | 0.08% · 3/6 |
| C · repeat | 8.86% · 4/6 | −9.67% · 1/6 | 9.28% · 5/6 | 6.49% · 6/6 | 3.99% · 6/6 | −0.79% · 2/6 |
| D · first | 26.20% · 5/6 | 3.84% · 3/6 | −1.08% · 3/6 | 6.54% · 6/6 | −0.17% · 2/6 | 0.35% · 6/6 |
| D · repeat | 12.13% · 5/6 | 3.97% · 5/6 | 2.79% · 4/6 | 6.54% · 6/6 | 0.01% · 3/6 | −0.29% · 2/6 |

In resident workers the first three columns compare response CPU
against unsplit Rust, the last three against scikit-learn.

| Resident models | Fashion | CIFAR | Arxiv | Fashion vs Python | CIFAR vs Python | Arxiv vs Python |
|---|---:|---:|---:|---:|---:|---:|
| B · resident | 19.69% · 6/6 | −2.00% · 3/6 | 7.61% · 4/6 | −10.71% · 0/6 | −21.49% · 0/6 | −27.15% · 0/6 |
| C · resident | 10.88% · 6/6 | 0.04% · 3/6 | 2.50% · 3/6 | −15.89% · 0/6 | −15.83% · 0/6 | −34.17% · 0/6 |
| D · resident | 7.73% · 5/6 | −1.04% · 3/6 | −1.76% · 1/6 | −25.53% · 0/6 | −19.56% · 0/6 | −43.23% · 0/6 |

The [block-size pilot](ridge-query-pilot.jsonl) alternated five
policies in one process, with five predictions per turn and six
rounds on each dataset. All 450 calls returned the same labels.
CPU savings vs the unsplit call looked promising even on CIFAR,
but those gains did not hold in the independent workers. Several
sizes round to the same block: for Fashion the first three columns
all use 512 rows. The variation between them illustrates the noise.

| Dataset | B | 2²¹ products | 3 × 2²⁰ products | 2²² products |
|---|---:|---:|---:|---:|
| Fashion | 6.52% | 3.39% | 2.51% | 3.42% |
| CIFAR | 20.58% | 20.73% | 15.09% | 14.03% |
| Arxiv | 10.92% | 2.43% | 8.09% | 8.53% |

Small calls stay unsplit. These separate diagnostic runs report
median elapsed microseconds over 11 calls in one process per build.
They check for large overheads, without paired timing evidence for a
speedup. Recordings: [unsplit](ridge-query-small-before.jsonl),
[A](ridge-query-small-first.jsonl), [B](ridge-query-small-after.jsonl)
and [D](ridge-query-small-wide.jsonl).

| Dataset | Rows | Unsplit · µs | D · µs |
|---|---:|---:|---:|
| Fashion | 1 | 11.08 | 9.50 |
| Fashion | 32 | 48.29 | 33.46 |
| Arxiv | 1 | 8.21 | 7.00 |
| Arxiv | 32 | 23.71 | 18.67 |

## Reproduce

Use the [BenchAtlas environment](benchatlas-v6/README.md#measure-the-wheels).
Install the release wheel at [`bb63a3ca`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/bb63a3cafebbc47f8062961d001f1bbe1bc48ede)
in `OLD`. Make a copy of that directory at `NEW`. From
[`4f41e557`](https://github.com/dmoliveira/scikit-learn-in-rust/commit/4f41e5572c75fc5d25733b88e181c2829abd90f0),
replace only the changed Python source in `NEW` before compiling both
sets of caches. Use absolute paths for both installations and the
BenchAtlas checkout `ATLAS`.

```sh
cp python/sklearn_rust/linear_model.py "$NEW/sklearn_rust/"
python -m compileall -q -f --invalidation-mode checked-hash \
  "$OLD/sklearn_rust" "$NEW/sklearn_rust"
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
python -B benchmarks/benchatlas.py "$ATLAS" \
  --datasets fashion cifar arxiv --tol 1e-4 \
  --rounds 6 --repeats 3 --three-way --check-bytecode --wrappers-only \
  --baseline "$OLD" --old-revision bb63a3cafebbc47f8062961d001f1bbe1bc48ede \
  --new-revision 4f41e5572c75fc5d25733b88e181c2829abd90f0 \
  --verify-screen docs/research/benchatlas-v6/screen.jsonl --output target/ridge-query.jsonl
python -B benchmarks/benchatlas_responses.py "$ATLAS" target/ridge-query.jsonl \
  --datasets fashion cifar arxiv --baseline "$OLD" --repeats 9 \
  --output target/resident.jsonl
```

For an independent repeat, run the first benchmark again with a new
output filename. For an offline report use the checkout containing
the studies. Replace `wide-confirm` with `wide` for the first run.

```sh
python3 -S benchmarks/benchatlas_report.py docs/research/ridge-query-wide-confirm.jsonl \
  --csv ridge-query.csv > ridge-query-report.md
```

| File | SHA-256 |
|---|---|
| First | `f87086f25b65b8906e02a5b58752fcd46b8e3d6ad58fe6845fb7a91716a93002` |
| First CSV | `6f6f9ccf3e6349b1c6b02b166c7f57389bafba78227c51eba776ca02debdae9a` |
| Repeat | `b0d95ba48bd72fef6e0c30f9c792833883608e13e88fce6ec1f5c9cfd4825ec5` |
| Repeat CSV | `a57f2d12e03d03f575c4db242b089adb2034a5fd8569334e349ed84febdaa1e9` |
| Resident | `cfca253a7d8c16ab3dc9595a81beed2993771d87ed52cb7a932fed4c78436e0f` |
