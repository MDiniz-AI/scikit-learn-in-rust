# Why measure memory before fitting?

The [first complete pass](uncached-candidate.jsonl) put new Rust ahead
of historical Rust on peak memory in only 16 of 71 cases. Yet in **all
69 batch cases**, the candidate already used more memory before fitting
anything. The median starting difference was **4.047 MiB** (range 3.188
to 5.344). In [v4](../benchatlas-v4/README.md) the median was zero.
Electricity interleaves updates and predictions, so its two replays have
no separate fit sample.

Both Rust wheels contained 45 Python sources. The historical installation
had 44 current bytecode files. The candidate had none. With cache writes
disabled, every fresh candidate worker compiled the wrapper on import.
Imports happen outside the timers, but memory retained by the interpreter
still counts toward peak RSS.

## Same wheel, different cache

We used the same 455 training rows and 114 queries as the Cancer logistic
case. For each wheel we made two copies, compiled one with checked source
hashes and left the other without bytecode. Both used the same import
path through the worker and `python -B`, which allows cache reads but
disables writes. Six rounds reversed each random order in the next
round. All 24 fresh workers returned identical probabilities in 20 steps.

| Wheel | Precompiled start | Uncached start | Paired increase, median [range] | Higher when uncached |
|---|---:|---:|---:|---:|
| `fdfa4413` | 62.148 | 66.297 | 4.109 [3.406, 4.922] | 6/6 |
| `58fdd635` | 62.375 | 66.461 | 4.227 [4.016, 4.312] | 6/6 |

All values are MiB. The first two columns are medians; the third takes
the difference within each pair first. [Raw trials](bytecode.jsonl)
include the extension and wrapper hashes. This control isolates an
import cost on one small dataset. It cannot tell us how much memory a
different allocator or workload would retain.

The first pass also recorded 40 faster fits, 44 faster responses, 64
lower peaks and 24 joint wins against scikit-learn. Against historical
Rust the counts were 55, 54, 16 and 15. All three engines reproduced
their v4 results. We retained this run for diagnosis and repeated the
entire study with matched caches. No fixed offset was subtracted.

## Reproduce

Use the two release installations and environment from the v5 study.
`OLD` and `NEW` point to the directories containing `sklearn_rust`.
The [control](../../../benchmarks/benchatlas_bytecode.py) works on
temporary copies. The report command only needs the standard library.

```sh
python benchmarks/benchatlas_bytecode.py "$ATLAS" "$OLD" "$NEW" \
  --output target/bytecode.jsonl
python3 -S benchmarks/benchatlas_report.py docs/research/benchatlas-v5/uncached-candidate.jsonl \
  --verify-replay docs/research/benchatlas-v4/screen.jsonl > diagnostic.md
```

The first pass used [runner `4ae03568`](https://github.com/dmoliveira/scikit-learn-in-rust/tree/4ae03568cc8c8ade75c7903724410639b5d347ae/benchmarks)
and `PYTHONDONTWRITEBYTECODE=1`. Its SHA-256 is
`04cd0c69e69f411380aa5b424278e51417170f7a670b0e4579d17f660687b9a3`.
The control used [the checked runner](https://github.com/dmoliveira/scikit-learn-in-rust/tree/aee5a9c20063843ebcdbe8916309f01bb02cd581/benchmarks);
its recording has SHA-256
`fecb78f8af4b5bfcaf6bd44ac0cbc5edcfb8c9e904670b60daa64aa20969f17a`.
