# When do three sparse flags cost more than a dense array?

Take 32,768 rows and 256 numeric features. Store four readings per row,
including explicit zeros and NaNs. Would you keep just the missingness
flags sparse too?

| Buffer | Dense bytes | Sparse bytes |
|---|---:|---:|
| Input, 256 features | 67,108,864 | 1,703,940 |
| Imputed values and flags, 258 columns | 67,633,152 | 1,721,356 |
| Boolean flags alone, 3 columns | 98,304 | 225,296 |

The **three flags** are almost half full. A dense Boolean occupies one
byte. In the measured CSC output, each of the 45,056 true entries occupies
one byte **plus four for its row index**. Add four 32-bit column offsets:
`45,056 × 5 + 16 = 225,296`. For the combined output, each stored value
instead costs eight bytes plus four. Its 143,360 entries and 259 offsets
still take much less space than a dense matrix. These are array buffer
sizes. They exclude Python object headers, fitted state and temporary copies.

## Which readings count?

Column 0 repeats `[1, NaN, 1, 4]`. It fills with **2** for the mean and
**1** for the median. Columns 1–253 take turns storing an integer from
−2 to 2. The absent entries count as zeros, so each median is zero.
Column 254 stores one NaN per eight rows and otherwise stores zeros.
Column 255 is always missing. It loses its value column but keeps its
flag: **255 + 3 = 258**. Try [the four-column version](../fitted-state.md#what-does-a-blank-sparse-reading-mean).

The [runner](../../benchmarks/studies/impute_storage.py) constructs the
expected entries by output coordinate. It checks the learned statistics,
three original column IDs, every dense result in 256-row blocks and the
exact sparse offsets, indices and values, including stored zeros. The
absolute tolerance for dense values and statistics is `1e-12`. The two
sparse implementations produced identical output buffer hashes in each
case. This is a numeric NaN exercise; a duplicate coordinate is a sum,
not a second row.

## What did the process use?

One Apple M5 Pro, Rust release extension, one thread per engine,
scikit-learn 1.10.0. Each row measures `fit_transform`, including conversion
from the indicated input and return to Python. **Flags** means standalone
`MissingIndicator`; mean and median include `add_indicator=True`.

| Operation | Python call | ms | RSS before (MiB) | Peak (MiB) | Growth (MiB) |
|---|---|---:|---:|---:|---:|
| Mean | Rust, dense | 68.829 | 192.938 | 321.961 | 129.008 |
| Mean | Rust, CSR | 1.852 | 129.266 | 136.445 | 6.969 |
| Mean | scikit-learn, CSR | 16.588 | 129.227 | 133.219 | 3.539 |
| Median | Rust, dense | 75.570 | 193.109 | 322.219 | 129.148 |
| Median | Rust, CSR | 1.921 | 128.789 | 136.859 | 7.922 |
| Median | scikit-learn, CSR | 14.925 | 128.977 | 133.477 | 4.078 |
| Flags | Rust, dense | 103.122 | 193.055 | 257.547 | 64.484 |
| Flags | Rust, CSR | 1.312 | 129.023 | 132.719 | 3.727 |
| Flags | scikit-learn, CSR | 1.189 | 129.383 | 129.961 | 0.523 |

Rust used more additional memory than scikit-learn for all three CSR
inputs. The binding owns a copy while working outside Python and converts
its output to CSC. The time comparison changed direction: the Rust CSR
call finished sooner for both imputers in all six rounds but for flags
alone in **one of six**.

| Operation | Dense Rust / CSR Rust time | CSR scikit-learn / CSR Rust time |
|---|---:|---:|
| Mean | 37.94 [35.24, 41.51] | 8.99 [8.53, 10.20] |
| Median | 40.81 [37.67, 44.28] | 7.17 [6.57, 7.92] |
| Flags | 76.14 [70.58, 84.19] | 0.88 [0.85, 0.88] |

Each round uses one of the six possible launch orders, with the reverse
immediately after each forward order. The [measurement helper](../../benchmarks/workload_curve.py)
samples resident memory during the first call at a requested 0.5 ms
interval. Very short peaks can be missed. Input preparation precedes the
baseline. The next five calls supply one worker median. Tables show
medians across rounds, calculating growth and ratios **before** taking
medians. Brackets are the 2.5th and 97.5th percentiles over all 27
resamples of three forward/reverse pairs. These describe one busy host
and one sparsity pattern. They cannot predict a crossover on a different
machine or with more columns reporting gaps.

## Reproduce

Use [revision `213963e0`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/213963e028c6e2f8c7b601a8cb3ff0474c3cf82e)
in a fresh Python 3.12 environment. The profile starts 54 fresh workers.
Choose an unused output path.

```sh
python -m pip install -r benchmarks/requirements.txt maturin==1.16.0 psutil==7.2.2 pytest
maturin develop --release --locked
cargo test --locked --features serde --test sparse_imputation
python -m pytest -q tests/test_sparse_imputation.py
python benchmarks/studies/impute_storage.py --output target/impute-storage.json
```

Compare `results.source` and each case's `buffers` with the
[recorded trials](impute-213963e0.json) before comparing time. The report
also records the local extension digest, compiler, source hashes, load and
thermal diagnostics. The extension digest can change across builds.
