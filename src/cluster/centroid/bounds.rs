//! One lower bound per sample on the distance to any *other* center.
//!
//! A scan establishes the runner-up distance. The triangle inequality lets
//! us reduce that bound by the largest center movement on subsequent steps.
//! If the old winner still beats this bound, only its distance needs updating.
use super::{Batch, Features, Matrix, Tiles, distance2};
use rayon::prelude::*;

const BLOCK: usize = 512;

pub(super) fn workspace(batch: Batch<'_>, centers: &Matrix) -> Option<Vec<f64>> {
    let (k, p) = centers.dim();
    if batch.ids.is_some()
        || batch.len() < BLOCK
        || k < 8
        || p < 256
        || centers.len() > Tiles::MAX_VALUES
        || !matches!(batch.x, Features::Dense(x) if x.is_standard_layout())
    {
        return None;
    }
    let mut lower = Vec::new();
    lower.try_reserve_exact(batch.len()).ok()?;
    lower.resize(batch.len(), 0.);
    Some(lower)
}

impl Tiles {
    pub(super) fn reassign(
        &self,
        x: &Matrix,
        old: &Matrix,
        centers: &Matrix,
        rows: &mut [(usize, f64)],
        lower: &mut [f64],
    ) -> bool {
        let p = centers.ncols();
        // Enclose the true norm even after subtraction, squaring, p ordered
        // nonnegative additions and sqrt. Packing caps p at 2^17 here, so
        // even twice the accumulated relative error fits inside this slack.
        // The absolute allowance covers p underflowed squares.
        let slack = (p + 4) as f64 * 8. * f64::EPSILON;
        let tiny = (p + 4) as f64 * f64::MIN_POSITIVE.sqrt();
        let upper = |d: f64| d.sqrt() * (1. + slack) + tiny;
        let movement = old
            .rows()
            .into_iter()
            .zip(centers.rows())
            .map(|(a, b)| upper(distance2(a, b)))
            .fold(0., f64::max);
        let data = x.as_slice().unwrap();
        let points = centers.as_slice().unwrap();
        rows.par_chunks_mut(BLOCK)
            .zip(lower.par_chunks_mut(BLOCK))
            .enumerate()
            .map(|(block, (pairs, bounds))| {
                let data = &data[block * BLOCK * p..];
                let row = |i: usize| &data[i * p..(i + 1) * p];
                let center = |j: usize| &points[j * p..(j + 1) * p];
                let scan = |i, pair: &mut (usize, f64), bound: &mut f64| {
                    let (winner, second) = self.two_nearest(row(i));
                    let changed = pair.0 != winner.0;
                    *pair = winner;
                    *bound = if second.is_finite() {
                        second.sqrt() * (1. - slack) - tiny
                    } else {
                        0.
                    };
                    changed
                };
                let mut changed = false;
                let mut ids = [0; 4];
                let mut used = 0;
                for i in 0..pairs.len() {
                    bounds[i] = (bounds[i] - movement).next_down();
                    // Use the previous distance only to decide whether to try.
                    if bounds[i] > pairs[i].1.sqrt() {
                        ids[used] = i;
                        used += 1;
                    } else {
                        changed |= scan(i, &mut pairs[i], &mut bounds[i]);
                    }
                    if used == 0 || (used < ids.len() && i + 1 < pairs.len()) {
                        continue;
                    }
                    // Unused lanes in the tail refer to valid rows in this block.
                    let distances = refresh(ids.map(|j| (row(j), center(pairs[j].0))), p);
                    for (&j, d) in ids[..used].iter().zip(distances) {
                        // Any rival with a rounded sum <= d would have true
                        // distance <= upper(d). Rescan on ties or uncertainty.
                        if upper(d) < bounds[j] {
                            pairs[j].1 = d;
                        } else {
                            changed |= scan(j, &mut pairs[j], &mut bounds[j]);
                        }
                    }
                    used = 0;
                }
                changed
            })
            .reduce(|| false, |a, b| a | b)
    }

    fn two_nearest(&self, row: &[f64]) -> ((usize, f64), f64) {
        fn scan<const N: usize>(tiles: &[[f64; N]], row: &[f64]) -> ((usize, f64), f64) {
            let mut best = (0, f64::INFINITY);
            let mut second = f64::INFINITY;
            // A repeated padding center can only lower the bound.
            for (i, tile) in tiles.chunks_exact(row.len()).enumerate() {
                for (j, d) in Tiles::distances(tile, row).into_iter().enumerate() {
                    if d < best.1 {
                        second = best.1;
                        best = (i * N + j, d);
                    } else {
                        second = second.min(d);
                    }
                }
            }
            (best, second)
        }
        match self {
            Self::Eight(t) => scan(t, row),
            Self::Ten(t) => scan(t, row),
            Self::Twelve(t) => scan(t, row),
        }
    }
}

// Compute candidate distances in parallel without reordering any additions.
#[inline(never)]
fn refresh(rows: [(&[f64], &[f64]); 4], p: usize) -> [f64; 4] {
    let mut sums = [0.; 4];
    for j in 0..p {
        for (sum, &(x, c)) in sums.iter_mut().zip(&rows) {
            *sum += (x[j] - c[j]).powi(2);
        }
    }
    sums
}
