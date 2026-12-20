//! Numeric cut estimation and feature-major byte storage.
use crate::{Matrix, Result, Vector, mt19937::Mt19937, preprocessing::quantiles};

pub(super) const MISSING: u8 = u8::MAX;
const SAMPLE_LIMIT: usize = 200_000;
// Buffer at most two sample lengths, even when binning millions of rows.
const COLUMN_BLOCK: usize = 2 * SAMPLE_LIMIT;
// Keep +infinity available as the tree's observed-vs-missing sentinel.
const MAX_CUT: f64 = 1e300;

fn percentile(values: &[f64], q: f64) -> f64 {
    // Called only with more distinct values than bins, so the requested
    // rank always has two neighbors. NumPy interpolates from the upper
    // neighbor even at a non-integer rank (zero times infinity is NaN).
    let rank = q * values.len() as f64;
    let j = rank as usize;
    let (a, b) = (values[j - 1], values[j]);
    if a.is_infinite() || b.is_infinite() {
        let fraction = if rank.fract() == 0. { 0.5 } else { 0. };
        return b - (b - a) * fraction;
    }
    quantiles::landmark(values, 0, q)
}

fn percentiles(limit: usize) -> impl Iterator<Item = f64> {
    // Preserve linspace's order of operations: one ULP can turn a jump
    // into an interior rank.
    let step = 100. / limit as f64;
    (1..limit).map(move |j| j as f64 * step / 100.)
}

fn quantile_cuts(limit: usize, percentile: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut cuts: Vec<_> = percentiles(limit)
        .map(percentile)
        .filter(|v| !v.is_nan())
        .collect();
    cuts.dedup();
    clip(cuts)
}

fn clip(mut cuts: Vec<f64>) -> Vec<f64> {
    // Match the reference order: deduplicate first, then clip.
    for cut in &mut cuts {
        *cut = cut.min(MAX_CUT);
    }
    cuts
}

fn thresholds<T>(
    sorted: &[T],
    limit: usize,
    value: impl Fn(&T) -> f64,
    percentile: impl Fn(f64) -> f64,
) -> Vec<f64> {
    let mut cuts = Vec::new();
    for pair in sorted.windows(2) {
        let (lo, hi) = (value(&pair[0]), value(&pair[1]));
        if lo == hi {
            continue;
        }
        if cuts.len() == limit - 1 {
            return quantile_cuts(limit, percentile);
        }
        // Adjacent floats still have to fall on opposite sides of <=.
        let mid = lo.midpoint(hi);
        if !mid.is_nan() {
            cuts.push(if mid == hi && hi.is_finite() { lo } else { mid });
        }
    }
    clip(cuts)
}

// Select the middle requested rank, then recurse on disjoint slices.
// No sort is needed inside a bin. Ranks are strictly increasing.
fn select_ranks(values: &mut [f64], start: usize, ranks: &[usize]) {
    if ranks.is_empty() {
        return;
    }
    let mid = ranks.len() / 2;
    let rank = ranks[mid];
    let (left, _, right) = values.select_nth_unstable_by(rank - start, f64::total_cmp);
    select_ranks(left, start, &ranks[..mid]);
    select_ranks(right, rank + 1, &ranks[mid + 1..]);
}

fn unweighted(values: &mut [f64], limit: usize) -> Vec<f64> {
    // A prefix can prove that there are more distinct values than bins.
    // If it cannot, use the full sort. The ranks always use every draw.
    if values.len() >= 4096 {
        let probe = &mut values[..2 * limit];
        probe.sort_unstable_by(f64::total_cmp);
        if probe.windows(2).filter(|v| v[0] != v[1]).count() >= limit {
            // With at most 255 bins the pairs cannot overlap. Keep both
            // neighbors for jumps and for NumPy's infinity convention.
            let ranks: Vec<_> = percentiles(limit)
                .flat_map(|q| {
                    let j = (q * values.len() as f64) as usize;
                    [j - 1, j]
                })
                .collect();
            select_ranks(values, 0, &ranks);
            return quantile_cuts(limit, |q| percentile(values, q));
        }
    }
    values.sort_unstable_by(f64::total_cmp);
    thresholds(values, limit, |&v| v, |q| percentile(values, q))
}

pub(super) struct Bins {
    pub thresholds: Vec<Vec<f64>>,
    // Original row indices, so derivatives need no second copy of X.
    pub columns: Vec<Vec<u8>>,
    // Held-out positions also contain MISSING. Only training rows count.
    pub has_missing: Vec<bool>,
}

fn assign(cuts: &[f64], rows: &[usize], column: &[f64], bins: &mut [u8]) -> bool {
    let mut missing = false;
    let mut filled = 0;
    if cuts.len() >= 16 {
        // Search eight rows together to overlap independent cut lookups.
        // Each lane starts with cuts.len() + 1 possible insertion points.
        for (ids, values) in rows
            .as_chunks::<8>()
            .0
            .iter()
            .zip(column.as_chunks::<8>().0)
        {
            let mut lo = [0; 8];
            let mut len = cuts.len() + 1;
            while len > 1 {
                let step = len / 2;
                len -= step;
                for k in 0..8 {
                    if cuts[lo[k] + step - 1] < values[k] {
                        lo[k] += step;
                    }
                }
            }
            for k in 0..8 {
                if values[k].is_nan() {
                    missing = true;
                } else {
                    bins[ids[k]] = lo[k] as u8;
                }
            }
            filled += 8;
        }
    }
    for (&i, &v) in rows[filled..].iter().zip(&column[filled..]) {
        if v.is_nan() {
            missing = true;
        } else {
            bins[i] = cuts.partition_point(|&c| c < v) as u8;
        }
    }
    missing
}

impl Bins {
    pub fn fit(
        x: &Matrix,
        weights: Option<&Vector>,
        rows: &[usize],
        limit: usize,
        seed: u32,
    ) -> Result<Self> {
        // Apply weights exactly once when learning cuts: as frequencies
        // in one shared draw, or as masses in each column's exact CDF.
        let (sample, weights) = if rows.len() > SAMPLE_LIMIT {
            let mass = weights.map(|w| rows.iter().map(|&i| w[i]).collect());
            let ids = quantiles::resample(rows.len(), SAMPLE_LIMIT, mass, &mut Mt19937::new(seed))?;
            (Some(ids), None)
        } else {
            (None, weights)
        };
        let count = rows.len().min(SAMPLE_LIMIT);
        let mut values = Vec::with_capacity(if weights.is_none() { count } else { 0 });
        let mut pairs = Vec::with_capacity(if weights.is_some() { count } else { 0 });
        let mut edges = Vec::with_capacity(x.ncols());
        let mut columns = Vec::with_capacity(x.ncols());
        let mut has_missing = Vec::with_capacity(x.ncols());
        let mut column = Vec::with_capacity(rows.len().min(COLUMN_BLOCK));
        for col in x.columns() {
            // Read strided features in training order. Draws index that
            // partition; a repeated index contributes once per occurrence.
            column.clear();
            column.extend(rows.iter().take(COLUMN_BLOCK).map(|&i| col[i]));
            let cuts = if let Some(w) = weights {
                pairs.clear();
                pairs.extend(
                    rows.iter()
                        .zip(&column)
                        .filter_map(|(&i, &v)| (!v.is_nan() && w[i] > 0.).then_some((v, w[i]))),
                );
                quantiles::sort_cdf(&mut pairs);
                thresholds(
                    &pairs,
                    limit,
                    |p| p.0,
                    |q| quantiles::weighted(&pairs, q, true),
                )
            } else {
                values.clear();
                if let Some(ids) = &sample {
                    let at = |&i: &usize| column.get(i).copied().unwrap_or_else(|| col[rows[i]]);
                    values.extend(ids.iter().map(at).filter(|v| !v.is_nan()));
                } else {
                    values.extend(column.iter().copied().filter(|v| !v.is_nan()));
                }
                unweighted(&mut values, limit)
            };
            // Growth counts every row, including those with zero mass.
            let mut bins = vec![MISSING; x.nrows()];
            let mut missing = false;
            for (block, ids) in rows.chunks(COLUMN_BLOCK).enumerate() {
                if block > 0 {
                    column.clear();
                    column.extend(ids.iter().map(|&i| col[i]));
                }
                missing |= assign(&cuts, ids, &column, &mut bins);
            }
            edges.push(cuts);
            columns.push(bins);
            has_missing.push(missing);
        }
        Ok(Self {
            thresholds: edges,
            columns,
            has_missing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assignment_preserves_equality_missing_and_remainder_rows_for_every_cut_count() {
        for n in 1..=254 {
            let cuts: Vec<_> = (0..n).map(|i| i as f64).collect();
            let mut values = vec![f64::NEG_INFINITY, f64::NAN, f64::INFINITY];
            for &cut in &cuts {
                values.extend([cut, cut.next_up()]);
            }
            let rows: Vec<_> = (1..=values.len()).rev().collect();
            let mut bins = vec![MISSING; values.len() + 1];
            assert!(assign(&cuts, &rows, &values, &mut bins));
            assert_eq!(bins[0], MISSING);
            for (&i, &v) in rows.iter().zip(&values) {
                let expected = if v.is_nan() {
                    MISSING
                } else {
                    cuts.partition_point(|&cut| cut < v) as u8
                };
                assert_eq!(bins[i], expected, "{n} cuts, value {v}");
            }
        }
    }

    #[test]
    fn cuts_follow_exact_ranks_and_keep_late_values_outside_the_prefix() {
        let mut jumps: Vec<_> = (0..8192).rev().map(|i| i as f64).collect();
        assert_eq!(unweighted(&mut jumps, 4), [2047.5, 4095.5, 6143.5]);
        let mut ties = vec![4.; 8192];
        ties[8189..].copy_from_slice(&[-8., 3., 9.]);
        assert_eq!(unweighted(&mut ties, 4), [-2.5, 3.5, 6.5]);
        ties[4096] = 2.;
        assert_eq!(unweighted(&mut ties, 4), [4.]);
    }

    #[test]
    fn weighted_draws_index_the_partition_and_bins_index_the_original_rows() -> Result<()> {
        // RandomState(73).choice(n, 200000, p=w[rows]/w[rows].sum()),
        // then NumPy's averaged_inverted_cdf quartiles on rows[draws].
        for (n, expected) in [
            (200_001, [49_851., 100_043., 150_090.5]),
            (400_013, [99_700., 200_084.5, 300_180.5]),
        ] {
            let rows: Vec<_> = (1..=n).rev().collect();
            let w = Vector::from_shape_fn(n + 1, |i| {
                let level = i % 113;
                if level > 99 {
                    0.
                } else {
                    (1 + level % 5) as f64
                }
            });
            let mut x =
                Matrix::from_shape_fn(
                    (n + 1, 2),
                    |(i, j)| {
                        if j == 0 { i as f64 } else { (i % 2) as f64 }
                    },
                );
            x[[0, 0]] = f64::NAN; // held out
            x[[1, 1]] = f64::NAN; // last training row
            let bins = Bins::fit(&x, Some(&w), &rows, 4, 73)?;
            assert_eq!(bins.thresholds[0], expected);
            assert_eq!(bins.thresholds[1], [0.5]);
            assert_eq!(bins.has_missing, [false, true]);
            assert_eq!(bins.columns[0][0], MISSING);
            assert_eq!(bins.columns[1][1], MISSING);
            for i in 1..=n {
                let id = expected.iter().filter(|&&cut| i as f64 > cut).count();
                assert_eq!(bins.columns[0][i], id as u8);
            }
        }
        Ok(())
    }
}
