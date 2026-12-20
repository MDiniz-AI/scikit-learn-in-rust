# Fraud alerts: ranking improved, log loss got worse

**Credit Card Fraud:** selecting stronger regularization on earlier
transactions raised Rust’s average precision (AP) from **0.737544 to
0.746091**. Scikit-learn went from 0.740412 to 0.746091. Both models
ranked the later frauds better, but both assigned probabilities with
higher log loss.

**IEEE-CIS:** weaker regularization raised Rust’s ROC AUC from
**0.768767 to 0.770500**. Scikit-learn’s default, 0.770620, still
beat both selected models. Tightening the solver tolerance accounted
for most of Rust’s improvement.

These are two changes to a **recipe**. The [v6 screen](benchatlas-v6/README.md)
keeps the original defaults. The two later periods were already known
from the screen. We chose the penalties using only earlier transactions
and [published all four choices](https://github.com/dmoliveira/scikit-learn-in-rust/issues/662#issuecomment-7893719275)
before evaluating the new recipes. Each dataset has just one later
period, so the results cannot establish how well the choices will hold
up on another month.

## What did the penalties change?

1. **Default:** `alpha=1`, `tol=1e-4`, `max_iter=500`, as in the screen.
2. **Tight control:** same penalty with `tol=1e-7`, `max_iter=1000`.
3. **Selected:** same tight settings, but use the penalty that won on
   the training windows. Both engines chose `100` on Fraud and `0.1` on
   IEEE. These are opposite ends of the grid.

The scores below use the full two-column probability responses from
[fresh refits](fraud-holdout.jsonl). Larger AP and ROC AUC are better.
Lower log loss is better. “Steps” is the fitted solver iteration count.

| Period | Engine | Recipe | Score ↑ | Log loss ↓ | Steps |
|---|---|---|---:|---:|---:|
| Fraud · AP | Rust | Default | 0.73754424 | 0.003118571 | 18 |
| | Rust | Tight control | 0.73698940 | 0.003100701 | 63 |
| | Rust | Selected | 0.74609081 | 0.003242614 | 35 |
| | scikit-learn | Default | 0.74041188 | 0.003089618 | 22 |
| | scikit-learn | Tight control | 0.73699780 | 0.003100753 | 60 |
| | scikit-learn | Selected | 0.74609064 | 0.003242634 | 31 |
| IEEE · ROC AUC | Rust | Default | 0.76876674 | 0.132355468 | 108 |
| | Rust | Tight control | 0.77000218 | 0.132558849 | 419 |
| | Rust | Selected | 0.77049952 | 0.132625466 | 373 |
| | scikit-learn | Default | 0.77062002 | 0.131984839 | 100 |
| | scikit-learn | Tight control | 0.77000163 | 0.132558361 | 479 |
| | scikit-learn | Selected | 0.77049720 | 0.132625619 | 431 |

On Fraud, tighter stopping alone **lost** 0.000555 AP in Rust.
Changing the penalty then gained 0.009101. On IEEE those changes gained
0.001235 and 0.000497 respectively. At the selected settings the engines
differed by less than 0.000003 on both ranking metrics. All four default
probability hashes and step counts matched the screen.

If the application uses a fixed review queue, ranking is relevant. If
it uses the probabilities to estimate expected losses, the increase in
log loss matters. No decision threshold was tuned here.

## How did we select each model?

Use the [same splits and sources](benchatlas-v5/report.md#data-and-split-notes)
as the screen. Fraud has 227,845 training and 56,962 later rows, with 30
features. IEEE has 472,431 training and 118,109 later rows. Its 35 encoded
features come from the transaction and identity tables. Training stops
before `TransactionDT=12192842`.

For each dataset, cut the **training period** at 55%, 70%, 85% and 100%.
Move a cut to the first transaction with the same timestamp so a tie
stays in the later block. Fit on the entire prefix, then validate on the
next block. Each validation block enters the next training prefix.

| Dataset | Window | Fit rows | Validation rows | Last fit time | First validation time |
|---|---:|---:|---:|---:|---:|
| Fraud | 1 | 125,310 | 34,181 | 77612 | 77613 |
| Fraud | 2 | 159,491 | 34,174 | 112553 | 112555 |
| Fraud | 3 | 193,665 | 34,180 | 130237 | 130238 |
| IEEE | 1 | 259,837 | 70,864 | 6223140 | 6223143 |
| IEEE | 2 | 330,701 | 70,865 | 8121448 | 8121450 |
| IEEE | 3 | 401,566 | 70,865 | 10117618 | 10117643 |

Learn numeric medians and one-hot categories for IEEE separately on
each prefix. Ignore unseen categories in validation. Fraud’s prepared
columns are complete and numeric. Standardize each design on its own
training prefix. Give both engines identical float64 inputs.

The [48 validation workers](fraud-selection.jsonl) fit independent L2
models, with `alpha=1/C`. Rank the validation rows by decision margin
to avoid rounding saturated probabilities into ties. The winner has
the highest unweighted mean of three scores; the first maximum wins
a tie. **Every window** preferred the same endpoint as its mean.

| Metric | Engine | Alpha | Window 1 | Window 2 | Window 3 | Mean ↑ |
|---|---|---:|---:|---:|---:|---:|
| AP | Rust | 100 | 0.86388967 | 0.63524762 | 0.70085036 | **0.73332921** |
| | Rust | 10 | 0.79432159 | 0.59097871 | 0.69038040 | 0.69189357 |
| | Rust | 1 | 0.77171634 | 0.55227813 | 0.68512954 | 0.66970800 |
| | Rust | 0.1 | 0.76812388 | 0.55103400 | 0.68280598 | 0.66732129 |
| | scikit-learn | 100 | 0.86388970 | 0.63524770 | 0.70085037 | **0.73332925** |
| | scikit-learn | 10 | 0.79432150 | 0.59097920 | 0.69038037 | 0.69189369 |
| | scikit-learn | 1 | 0.77171938 | 0.55227857 | 0.68512976 | 0.66970924 |
| | scikit-learn | 0.1 | 0.76819293 | 0.55103584 | 0.68280555 | 0.66734477 |
| ROC AUC | Rust | 100 | 0.74942112 | 0.76867882 | 0.77149541 | 0.76319845 |
| | Rust | 10 | 0.75600553 | 0.77479818 | 0.78333072 | 0.77137814 |
| | Rust | 1 | 0.76432135 | 0.77953514 | 0.78909847 | 0.77765165 |
| | Rust | 0.1 | 0.76636625 | 0.78012610 | 0.78972481 | **0.77873905** |
| | scikit-learn | 100 | 0.74942073 | 0.76867901 | 0.77149485 | 0.76319820 |
| | scikit-learn | 10 | 0.75600423 | 0.77479814 | 0.78333148 | 0.77137795 |
| | scikit-learn | 1 | 0.76431682 | 0.77953648 | 0.78909661 | 0.77764997 |
| | scikit-learn | 0.1 | 0.76636413 | 0.78012590 | 0.78972354 | **0.77873786** |

## What did it cost?

Times show **elapsed / process CPU** in milliseconds. For each of 60
fresh workers, sample RSS during warm-up and time two calls per phase.
Use the median of those two calls. Exclude imports, input preparation,
metric calculation and memory sampling from the timings. Peak RSS
includes the process, inputs, model and temporary storage. As in
[v6](benchatlas-v6/README.md#how-to-read-the-measurements), sampling
can miss brief peaks.

**Selection:** sum the 12 fit medians and the 12 validation margin
medians for one path. Report the largest peak of its 12 workers.
These are estimator costs for one sweep, excluding the final refit.

| Dataset | Engine | Fit ms | Validation ms | Peak MiB |
|---|---|---:|---:|---:|
| Fraud | Rust | 5,041.379 / 3,333.793 | 19.392 / 7.716 | 185.19 |
| Fraud | scikit-learn | 2,080.884 / 2,020.745 | 5.919 / 5.913 | 190.31 |
| IEEE | Rust | 50,515.670 / 41,771.574 | 78.328 / 20.306 | 320.75 |
| IEEE | scikit-learn | 32,802.296 / 29,237.051 | 15.903 / 14.697 | 262.88 |

**Refit and full probability response:** scikit-learn used less fit
CPU in all six comparisons. Rust’s selected IEEE worker peaked 71.31
MiB higher. Wall times varied widely: the selected Rust Fraud fits took
1,223 and 1,928 ms but consumed 325.1 and 325.6 ms of CPU. This is a
single round without a repeated speed comparison.

| Dataset | Engine | Recipe | Fit ms | Response ms | Peak MiB |
|---|---|---|---:|---:|---:|
| Fraud | Rust | Default | 231.776 / 178.488 | 22.546 / 1.857 | 207.03 |
| | Rust | Tight control | 774.760 / 555.555 | 3.899 / 1.461 | 194.75 |
| | Rust | Selected | 1,575.258 / 325.342 | 2.435 / 1.647 | 189.95 |
| | scikit-learn | Default | 157.891 / 132.814 | 2.751 / 1.503 | 203.38 |
| | scikit-learn | Tight control | 384.647 / 347.648 | 1.340 / 1.333 | 210.81 |
| | scikit-learn | Selected | 384.183 / 187.476 | 3.448 / 1.913 | 183.61 |
| IEEE | Rust | Default | 5,740.589 / 2,135.916 | 9.391 / 4.088 | 340.39 |
| | Rust | Tight control | 8,014.953 / 7,231.941 | 2.574 / 2.653 | 355.59 |
| | Rust | Selected | 6,359.802 / 5,953.448 | 3.760 / 3.552 | 369.77 |
| | scikit-learn | Default | 1,420.185 / 1,257.458 | 3.011 / 2.442 | 275.33 |
| | scikit-learn | Tight control | 6,850.499 / 5,979.217 | 2.948 / 2.918 | 231.70 |
| | scikit-learn | Selected | 4,821.707 / 4,067.771 | 2.334 / 2.297 | 298.45 |

## Reproduce

Use the [v6 environment](benchatlas-v6/README.md#measure-the-wheels)
on one thread with the `bf95fd5e` release wheel and checked-hash
bytecode, scikit-learn 1.10.0 and the verified BenchAtlas checkout.
Run from [the recorded driver revision](https://github.com/dmoliveira/scikit-learn-in-rust/blob/9358db02097d7c00c7990a47fc1b7c70b2599075/benchmarks/benchatlas_fraud.py).
The measurements used an Apple M5 Pro. The paths below must be fresh.

```sh
export PYTHONPATH="$NEW${PYTHONPATH:+:$PYTHONPATH}"
python -B benchmarks/benchatlas_fraud.py "$ATLAS" \
  --revision bf95fd5ee4d76bdcd886e33f48d98c1356fe587f \
  --screen docs/research/benchatlas-v5/screen.jsonl \
  --selection validation.jsonl
tail -1 validation.jsonl
shasum -a 256 validation.jsonl
```

Record the winners and digest before running the second command.
Recomputed timings will change the digest. The second step checks the
grid, winners, versions, scripts and Rust build identities and records
the digest of the selection file.

```sh
python -B benchmarks/benchatlas_fraud.py "$ATLAS" \
  --revision bf95fd5ee4d76bdcd886e33f48d98c1356fe587f \
  --screen docs/research/benchatlas-v5/screen.jsonl \
  --selection validation.jsonl --holdout later.jsonl
```

Both libraries rescored every output. The largest difference between
the **metric implementations on the same scores** was `4.45e-16`.
No worker warned or reached the iteration limit. Only measurements and
hashes are published.

| Recording | SHA-256 |
|---|---|
| [Validation, frozen in `30dfb90c`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/30dfb90cd0186b6a585d7ba6c69c1c7fe06d891a/docs/research/fraud-selection.jsonl) | `27027c48cbdacd7ce7fdace6f875bfae5bf0b608f4e233bdcf604689544f7049` |
| [Later holdouts](fraud-holdout.jsonl) | `eb9c6c9e1cfe1b9fb0f754eacdd36e234251306825d5b9bf51590186bc4fad70` |
