# SciFact: retrieve ten results without sorting every document

The [indexed query](../fitted-state.md#can-i-search-a-saved-corpus) returned the **same 3,000 ranked
document IDs** as both complete sorts. It answered 300 queries in
**3.87 ms**, versus **29.60 ms** with scikit-learn and partial selection
and **95.11 ms** with the scikit-learn full sort. Building the index
took 7.72 ms, more than either full-sort setup. Use it when you need
only the best matches and can keep the corpus in memory.

This [separate experiment](https://github.com/dmoliveira/scikit-learn-in-rust/issues/632#issuecomment-7888546132)
changes the retrieval algorithm. The [v3 case](https://dmoliveira.github.io/scikit-learn-in-rust/benchmarks/benchatlas.html?run=v3&case=beir-retrieve#results)
still times the same SciPy product and stable NumPy sort after each
library's TF-IDF transform.

## What did we measure?

[Six matched rounds](scifact-postings.jsonl) on one corpus. Times are
medians of round medians. The range covers all six round medians.
Peak RSS is the largest warm-up sample in either phase.

| Pipeline | Index ms | Response ms | Response range ms | Peak MiB | NDCG@10 ↑ |
|---|---:|---:|---:|---:|---:|
| Previous Rust + full sort | 6.703 | 82.791 | 76.742–104.968 | 145.9 | 0.628553 |
| scikit-learn + full sort | 6.260 | 95.115 | 79.547–116.849 | 182.5 | 0.628553 |
| scikit-learn + partial selection | 8.022 | 29.602 | 24.344–33.601 | 158.9 | 0.628553 |
| Rust index | 7.720 | 3.866 | 3.289–5.118 | 99.5 | 0.628553 |

Against partial selection the index won all six response comparisons,
with **86.2% median paired time saved** and speed ratios from 6.57×
to 8.84×. It also used less peak RSS in every pair. It won only two
of those six index builds, one against previous Rust and none against
the scikit-learn full sort. The 12.9 µs per query is a batch average;
it does not estimate single-request latency.

The shared BM25 control scored **0.659629**, better than every TF-IDF
variant. Faster exact selection cannot improve the score of the
underlying ranking.

## Why does it help?

The frozen inputs contain 5,183 documents, 35,899 terms and 300 test
queries. The count matrices hold 613,302 and 3,485 entries respectively.
The full sorts expand the sparse product into **1,554,900** scores.
The faster Python control builds the transposed CSR matrix up front.
For each query it finds the tenth score by partitioning, stably sorts
only the higher scores and fills any ties in corpus order.

Rust stores a list of documents and weights per term. Each query walks
only its terms' lists. It reuses one score buffer of length 5,183 across
the batch and returns two 300 × 10 arrays. With rare terms, the index
tracks the documents it touched and includes the first ten untouched
zeros as candidates. A zero can outrank a negative score when fractional
counts use log TF.

The [first index](scifact-postings-first.jsonl) did that for every query.
Its 16.326 ms response beat the full sorts but saved only 28.3% against
partial selection (22.766 ms). The 300 queries made 4,177,620 posting
visits and reached 1,417,788 distinct query-document pairs. Tracking
which documents had been touched was often more work than scanning them.

If posting visits reach the corpus size and `k` is at most half the
corpus, the [new index](../../src/feature_extraction/retrieval.rs)
instead scans the score buffer in document order. The shared nearest
neighbor selector keeps at most `2k` candidates. Once it has a cutoff,
no later document can win a tie with it. The timing comparisons above
use controls measured in the same rounds, since host speed varied
between recordings.

## What counts as an exact match?

Every worker had to return the full ordered ID matrix from v3. Both
new paths also returned scores for comparison with scikit-learn's full
product. The maximum absolute gap was `3.33e-16` for Rust and zero
for partial selection. Original ranking SHA-256, using the v3 float64
encoding: `1a795cf7bead0c4b578b6f2a4c5ee63b1a2821d23ea47f57627fdf491374a99b`.

Even the order of a multiply and an add matters for near ties.
With raw counts, query `[0.01, 0.1]` and documents `[32, 0]`, `[2, 3]`
and `[0, 3.2]`, row 1 scores `0.32` with fused accumulation and
`0.32000000000000006` if the product rounds first. The arm64 build
uses the fused update seen in SciPy here. Other targets keep separate
operations. Ties use the computed score and corpus order.

A separate 60-corpus stress test compared 189,864 scores and IDs from
180 concurrent calls against both SciPy products of the Rust-weighted
matrices and scalar fused accumulation. All matched. [Python checks](../../tests/test_text.py)
also cover duplicate columns, caller mutation, refitting, empty queries,
saved state, feature count mismatches and invalid `k`.

## Reproduce

Use the [v3 data and build instructions](benchatlas-v3/README.md) and
[runner at `43d6eeab`](https://github.com/dmoliveira/scikit-learn-in-rust/blob/43d6eeabb7472a00b2c73978b860bbeca5c44bcf/benchmarks/benchatlas_retrieval.py).
Install the previous default-feature release wheel from `cdec74de`
in `$OLD`, and `43d6eeab` in the active environment. For the first
recording use `2ffb28af` for the candidate and change the output path.
Apple M5 Pro, macOS 26.4.1, rustc 1.100.1, Python 3.12.16, NumPy
2.3.5, SciPy 1.18.1, scikit-learn 1.10.0, one requested thread.

```sh
python benchmarks/benchatlas_retrieval.py "$ATLAS" --baseline "$OLD" \
  --old-revision cdec74def34d547c9430d929c7c7d037f9ad0c78 \
  --new-revision 43d6eeabb7472a00b2c73978b860bbeca5c44bcf \
  --rounds 6 --repeats 3 --output scifact.jsonl
```

The vocabulary and IDF use only corpus documents. Test relevance
judgments enter only scoring. Shared tokenization, verification, process
startup and scoring are outside the timer. Indexing includes document
weighting with `sublinear_tf=True`. Response includes query weighting
and ranking. Each recording used 24 fresh workers, one warm-up per
phase and 144 timed calls without warnings. The order reversed in each
pair of rounds. RSS includes the runtime, arrays and fitted state;
brief peaks may escape sampling.
