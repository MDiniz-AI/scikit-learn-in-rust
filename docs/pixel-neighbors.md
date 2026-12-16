# Can an integer tie change the nearest neighbor?

Ask for five neighbors of an all-black image. The first twelve training
images start with `129, 1, 1`; image 12 starts with `1, 1, 129`. All
remaining pixels are zero. Who wins after dividing the pixels by 255?

In integer units, all thirteen squared distances are **16,643**. Taking
the five lowest row IDs would discard image 12. But the order of addition
matters after normalization:

```python
from math import sqrt

for pixels in [(129, 1, 1), (1, 1, 129)]:
    s = 0.0
    for p in pixels:
        s += (p / 255.0) ** 2
    print(sqrt(s).hex())
# 0x1.0306ff0716b78p-1
# 0x1.0306ff0716b77p-1
```

Image **12 wins by one floating-point step**. The ordered result must be
`12, 0, 1, 2, 3`. The [regression test](../tests/byte_neighbors.rs)
puts the winner just beyond the first partition of `2 × (5 + 1)` rows.

## Why keep a sixth neighbor?

The [scan](../src/neighbors/search/bytes.rs) checks that every value on
both sides equals `f64::from(byte) / 255.` for its recovered byte. If a
single entry fails, use the original floating-point search. For exact
grid inputs, use integer dot products to find `k + 1` rows, ordered by
squared distance and then training ID.

* If positions `k` and `k + 1` have different integer distances, all
  members of the first `k` are known. Recompute their distances in the
  original feature order and sort again. Ties **within** the first `k`
  can still change their order.
* If the boundary is tied, scan again and evaluate **every** row at or
  inside it with the original floating-point calculation. Keep only a
  bounded top-k buffer. This extra pass can be expensive on repeated data.
* A boundary at zero needs no second pass: every coordinate matches.
  When searching the training rows themselves, exclude only the query's ID.

This path requires a contiguous training matrix with 1,024–131,072 rows,
64–1,024 columns, at most 48 MiB of packed pixels, at least 32 queries
and `k ≤ 16`. Squared norms add at most 512 KiB. The buffers are shared
for one prediction call and are absent from the fitted state. The
[raw-byte path](byte-neighbors.md) takes priority for eligible integers.

### Could distinct squared distances cross?

With round-to-nearest binary64, let `u = 2⁻⁵³`. Each stored pixel differs
from its exact value by at most `u` in normalized units. A nonzero exact
gap is at least `1/255`, so rounding the two inputs changes that gap by
at most `510u` **relative**. Allow another rounding for subtraction,
two copies of the gap error when squaring, one rounding for the product
and at most 1,024 additions of nonnegative terms. Identical bytes have
an exactly zero gap. No nonzero term approaches overflow or underflow.

Even allowing the final rounded square root, the squared returned norm
in pixel units differs from the integer sum by less than
`4096u × 1024 × 255² < 0.001`. For example, the upper factor is bounded
by `(1 + 510u)² (1 + u)^(2 + 1 + 1024 + 2) < 1 + 4096u`, with the
analogous lower bound. This is far below half a squared pixel unit.
[Lean](../proofs/Neighbors.lean) checks `separated_pixel_shells` given
the half-unit bounds. The numerical argument supplies the hypotheses;
the theorem does not model the processor. The Rust tests also repeat
every distinct byte gap for 1,024 columns and challenge the ordering with
a one-unit difference near the largest sum.

## Reproduce the comparison

The [paired worker](../benchmarks/examples/digits_scan.rs) uses the
[pinned IDX files and original authors' terms](../BENCHMARKS.md#mnist-and-fashion-mnist-how-does-the-same-classifier-handle-different-images).
Use separate target directories for two checkouts, and new output paths.

```sh
# From the candidate checkout, with PANEL pointing at a checkout of
# 315bc8205a74be4bb4b18315568bff171d8931fd (IDX worker, original f64 scan).
cargo run --locked --release --manifest-path "$PANEL/Cargo.toml" \
  --target-dir target/panel-build -p sklearn-bench --example digits_scan -- \
  --save-worker target/original
cargo build --locked --release -p sklearn-bench --example digits_scan
cargo xtask dataset fetch mnist
cargo xtask dataset fetch fashion-mnist
cargo xtask benchmark digits --threads 1 --repeats 3 --output target/pixels/digits

compare() {
  name=$1
  shift
  target/release/examples/digits_scan --baseline target/original --threads 1 \
    --order-seed 729 --rounds 10 --repeats 3 --output "target/pixels/$name.json" "$@"
}
compare digits-matched-1
for data in mnist fashion-mnist; do
  compare "$data-matched-1" --images "$data"
  compare "$data-full-1" --images "$data" --full
  cargo xtask benchmark "$data-knn" --threads 1 --repeats 3 --output "target/pixels/$data"
done
```

On GitHub, choose **Reproduce the digits scan** and enable `images`.
The [workflow](../.github/workflows/digits-scan.yml) saves the run
revisions, library thread settings and reports. No dataset is uploaded.

The matched sweep uses 1,437 training rows and 1, 32, 360 or 4,096 queries.
Digits uses its seed-42 split. The two larger datasets use the first
training rows and first 360 official test images. Batches cycle through
the same held-out rows. `--full` uses 60,000 training rows and the first
32 or 256 test rows. The **separate** reference command scores all
10,000 test images in batches of 256, including the last 16.

Measure a warm-up with RSS sampling, then three timed calls. Check every
ordered top-five ID, distance and vote against a direct full sort outside
the timer. The [paired design](byte-neighbors.md#reproduce) balances build
order in blocks of two rounds; a round contributes one ratio of worker
medians. The interval resamples the five blocks, not individual calls or
repeated images. Comparisons across datasets change the data, not just
the feature count.
