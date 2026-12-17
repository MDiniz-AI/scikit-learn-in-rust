# Can two words disappear?

Imagine counting the animals in two photos. One photo contains a cat and
a dog. The other is empty. With a single signed hash column, both rows
read **zero**. Can you tell them apart?

| Photo | Cat | Dog | Signed column | Column without sign changes |
|---|---:|---:|---:|---:|
| Both animals | 1 | 1 | +1 − 1 = 0 | 2 |
| Empty | 0 | 0 | 0 | 0 |

`FeatureHasher` uses signed 32-bit MurmurHash3 with seed zero. The
magnitude modulo the width selects a column. The sign multiplies the
value. There is no training vocabulary: a new name can arrive at any
time. Different names can share a column.

```rust
use sklearn_rust::feature_extraction::FeatureHasher;

fn main() -> sklearn_rust::Result<()> {
    let rows = [[("cat", 1.), ("dog", 1.)], [("cat", 0.), ("dog", 0.)]];
    let one = FeatureHasher(1);
    let signed = one.transform_pairs(rows, true)?;
    assert_eq!(signed.to_dense().sum(), 0.);
    let (offsets, columns, values) = signed.into_parts();
    assert_eq!(offsets, [0, 1, 1]);
    assert_eq!(columns, [0]);
    assert_eq!(values, [0.]);
    assert_eq!(one.transform_pairs(rows, false)?.into_parts().2, [2.]);
    Ok(())
}
```

The first row has one **stored** zero because two nonzero readings
cancelled. The second emitted nothing. A dense row or a linear score
cannot distinguish these cases. A sparse consumer counting entries
can, until it drops explicit zeros. Neither form recovers the names.

**Try it:** change the width to 10. The cat lands in column 9 and the
dog in column 3. Turning off sign changes keeps those columns; it does
not take the absolute value of a negative input.

## Why keep the signs?

Compare the first photo with a third containing two cats. Their original
dot product is 2. Under a collision it is 4 with equal signs and 0 with
opposite signs. The mean across those two possibilities is still 2.
[Lean's `signed_bucket_average`](../proofs/Baselines.lean) proves this
identity for any two integer-valued rows with two features. It says
nothing about the accuracy of any one fixed hash.

## Where does rounding happen?

Python defaults to numeric mappings and CSR output. With `input_type="pair"`
each row supplies `(name, value)` pairs, so a name can repeat. With
`input_type="string"` each row supplies names, each worth one. A mapping
or pair with a string value such as `("pet", "cat")` contributes one
under `pet=cat`. Unicode uses UTF-8 without normalization. A byte key
is hashed as supplied. `fit` checks settings without reading the stream.

For two occurrences of `("cat", 1.9)` with `dtype=np.int32` and
`alternate_sign=False`, each contribution truncates to 1. The result
is **2**, not `int(3.8)`. Use float output for fractional counts.
Rust accumulates `f64` in input order. Python CSR uses SciPy's duplicate
reduction; NumPy-only dense output (`sparse_output=False`) adds in
input order. Floating-point addition can depend on that order.

## Check the sparse result

Run `cargo xtask reference hashing_reference`. The [recorded comparison](reliability/runs/hashing-a70feef.txt)
checks the two signs at widths 1, 257 and 262,147 on the same 65,539
rows. The wide output alone would take over 128 GiB as dense `f64`.
The [test](../benchmarks/tests/hashing_reference.rs) compares all row
boundaries, columns and value bits, including raw non-UTF-8 bytes,
empty rows, repeated names and exact cancellations.

[Replay the Python suites](../CONTRIBUTING.md#replay-the-encoder-suite) ·
[Explore the evidence](https://dmoliveira.github.io/scikit-learn-in-rust/reliability/?model=feature_extraction.FeatureHasher) ·
[Compare transform time and memory](../BENCHMARKS.md#does-streaming-feature-names-help)
