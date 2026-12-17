# What work survives an interrupted search?

## Decision rule for the repeat

Keep the [original rule](https://github.com/dmoliveira/scikit-learn-in-rust/blob/22ab0a9a36e62dfc1d6669f24277f606c6ea25d9/docs/research/pilots.md)
and [original workload](resume-8942545.json). Continue only if the
resumed search:

1. Matches all ordered fold scores **bit for bit**, the winner and the
   generator position of a fresh 40-fit search.
2. Rejects a changed input before another fit or checkpoint write.
3. Requires at least one third fewer fits after restart. Measure saved
   work separately from elapsed time.

Use the same data, eight configurations, five folds, per-fit seed
sequence, scoring and interruption after 17 completed fits. Compare four
fresh-process pairs. In each pair measure a saved prefix, then compare
two ways to finish: rerun all fits without writes or resume and continue
checkpointing. Alternate order, twice each way. Record search time, time
spent writing checkpoints and whole-process time. Count the prefix as
sunk for both restart options. Show the total cost separately.

Before trusting a restart, test an abrupt process exit between flushing a
new file and replacing the previous one. The last complete checkpoint
must remain readable and resuming it must produce the uninterrupted
state. Also check damaged records with recomputed checksums: a digest
alone cannot validate the meaning of a field.
