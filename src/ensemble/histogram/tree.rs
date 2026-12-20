use super::{
    HistBoostingOptions,
    bins::{Bins, MISSING},
    features::Features,
};
use crate::Result;
use ndarray::ArrayView1;
use std::{cmp::Ordering, collections::BinaryHeap, ops::Range};

/// Children occupy adjacent slots `left` and `left + 1`. A threshold of
/// +infinity separates observed values from NaNs. Leaf values include shrinkage.
#[derive(Clone, Debug, PartialEq)]
pub enum HistNode {
    Split {
        feature: usize,
        threshold: f64,
        missing_left: bool,
        left: usize,
        /// Twice the reduction in regularized quadratic loss before shrinkage.
        gain: f64,
    },
    Leaf {
        value: f64,
        count: usize,
    },
}

#[derive(Debug)]
pub struct HistTree {
    nodes: Vec<HistNode>,
    depth: usize,
}

#[inline]
pub(super) fn goes_left(value: f64, threshold: f64, missing_left: bool) -> bool {
    // NaN compares false even at the observed-vs-missing +infinity cut.
    (value <= threshold) | (missing_left & value.is_nan())
}

impl HistTree {
    pub fn nodes(&self) -> &[HistNode] {
        &self.nodes
    }
    pub fn depth(&self) -> usize {
        self.depth
    }
    pub fn n_leaves(&self) -> usize {
        self.nodes.len().div_ceil(2)
    }
    pub(super) fn leaf(&self, row: ArrayView1<f64>) -> (usize, f64) {
        let mut id = 0;
        loop {
            match self.nodes[id] {
                HistNode::Leaf { value, .. } => return (id, value),
                HistNode::Split {
                    feature,
                    threshold,
                    missing_left,
                    left,
                    ..
                } => {
                    id = left + usize::from(!goes_left(row[feature], threshold, missing_left));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    g: f64,
    h: f64,
    count: usize,
}

impl Stats {
    fn add(self, other: Self) -> Self {
        Self {
            g: self.g + other.g,
            h: self.h + other.h,
            count: self.count + other.count,
        }
    }
    fn score(self, lambda: f64) -> f64 {
        self.g / (self.h + lambda) * self.g
    }
}

struct Split {
    feature: usize,
    bin: usize,
    missing_left: bool,
    gain: f64,
    children: [Stats; 2],
}

struct Pending {
    id: usize,
    rows: Range<usize>,
    depth: usize,
    split: Split,
}

// Best-first growth; earlier nodes win exact gain ties.
impl Ord for Pending {
    fn cmp(&self, other: &Self) -> Ordering {
        self.split
            .gain
            .total_cmp(&other.split.gain)
            .then(other.id.cmp(&self.id))
    }
}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Pending {}

// Guard tiny curvatures, particularly for saturated probabilities.
const MIN_HESSIAN: f64 = 1e-3;

struct Search<'a> {
    bins: &'a Bins,
    derivatives: &'a [(f64, f64)],
    unit_curvature: bool,
    indicators: bool,
    options: HistBoostingOptions,
    residual_leaves: bool,
}

type Histogram = [Stats; 256];

// Binary indicator columns repeatedly update the same bins. Keep both
// sides in registers and preserve the sample order in each of the sums.
#[inline(never)]
fn indicators<const N: usize>(
    rows: &[usize],
    derivatives: &[(f64, f64)],
    columns: [&[u8]; N],
    histograms: &mut [Histogram; N],
) {
    let mut low = [(0., 0.); N];
    let mut high = low;
    let mut ones = [0; N];
    for &i in rows {
        let (g, h) = derivatives[i];
        for k in 0..N {
            let bit = columns[k][i];
            ones[k] += bit as usize;
            low[k].0 += if bit == 0 { g } else { 0. };
            low[k].1 += if bit == 0 { h } else { 0. };
            high[k].0 += if bit != 0 { g } else { 0. };
            high[k].1 += if bit != 0 { h } else { 0. };
        }
    }
    for k in 0..N {
        histograms[k][0] = Stats {
            g: low[k].0,
            h: low[k].1,
            count: rows.len() - ones[k],
        };
        histograms[k][1] = Stats {
            g: high[k].0,
            h: high[k].1,
            count: ones[k],
        };
    }
}

impl Search<'_> {
    fn best(
        &self,
        rows: &[usize],
        parent: Stats,
        depth: usize,
        features: &mut Features,
    ) -> Result<Option<Split>> {
        let cfg = self.options;
        if cfg.max_depth == Some(depth)
            || rows.len() / 2 < cfg.min_samples_leaf
            || (depth == 0 && parent.h < MIN_HESSIAN)
        {
            return Ok(None);
        }
        // The reference asks the splitter for candidates before learning
        // that even two minimum-curvature children would be impossible.
        let columns = features.draw();
        if parent.h < 2. * MIN_HESSIAN {
            return Ok(None);
        }
        let base = parent.score(cfg.l2_regularization);
        let mut best = None;
        let (blocks, tail) = columns.as_chunks::<4>();
        self.scan(blocks, rows, base, &mut best)?;
        match tail.len() {
            0 => (),
            1 => self.scan(tail.as_chunks::<1>().0, rows, base, &mut best)?,
            2 => self.scan(tail.as_chunks::<2>().0, rows, base, &mut best)?,
            _ => self.scan(tail.as_chunks::<3>().0, rows, base, &mut best)?,
        }
        Ok(best)
    }

    // Read each derivative pair once per block. Four byte columns use
    // 24 KiB of histogram scratch, independent of the table's width.
    // Each bin still sees rows in order, and ties still use feature order.
    fn scan<const N: usize>(
        &self,
        blocks: &[[usize; N]],
        rows: &[usize],
        base: f64,
        best: &mut Option<Split>,
    ) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let mut histograms = [[Stats::default(); 256]; N];
        let mut suffix = [Stats::default(); 256];
        for block in blocks {
            let columns = block.map(|f| self.bins.columns[f].as_slice());
            for (hist, &feature) in histograms.iter_mut().zip(block) {
                hist[..=self.bins.thresholds[feature].len()].fill(Stats::default());
                hist[MISSING as usize] = Stats::default();
            }
            if self.indicators
                && rows.len() >= 256
                && block
                    .iter()
                    .all(|&j| self.bins.thresholds[j].len() == 1 && !self.bins.has_missing[j])
            {
                indicators(rows, self.derivatives, columns, &mut histograms);
            } else {
                let unit = self.unit_curvature && rows.len() >= 256;
                for &i in rows {
                    let (g, h) = self.derivatives[i];
                    for k in 0..N {
                        let bin = &mut histograms[k][columns[k][i] as usize];
                        bin.g += g;
                        bin.h += h;
                        if !unit {
                            bin.count += 1;
                        }
                    }
                }
                if unit {
                    // Only unit curvature makes the sum an exact count.
                    // Zero-weight rows still contribute to ordinary counts.
                    for (hist, &feature) in histograms.iter_mut().zip(block) {
                        for bin in &mut hist[..=self.bins.thresholds[feature].len()] {
                            bin.count = bin.h as usize;
                        }
                        hist[MISSING as usize].count = hist[MISSING as usize].h as usize;
                    }
                }
            }
            for (hist, &feature) in histograms.iter().zip(block) {
                if hist[MISSING as usize].count == 0 {
                    self.consider::<false>(feature, hist, &mut suffix, base, best)?;
                } else {
                    self.consider::<true>(feature, hist, &mut suffix, base, best)?;
                }
            }
        }
        Ok(())
    }

    fn consider<const MISSING_ROWS: bool>(
        &self,
        feature: usize,
        hist: &[Stats; 256],
        suffix: &mut [Stats; 256],
        base: f64,
        best: &mut Option<Split>,
    ) -> Result<()> {
        let cfg = self.options;
        let n = self.bins.thresholds[feature].len() + 1;
        // Separate prefix and suffix sums avoid losing a light child
        // by subtracting two almost equal large Hessians.
        suffix[n] = Stats::default();
        for j in (0..n).rev() {
            suffix[j] = hist[j].add(suffix[j + 1]);
        }
        let missing = if MISSING_ROWS {
            hist[MISSING as usize]
        } else {
            Stats::default()
        };
        // Discrete gradients tie often. For median and quantile trees,
        // match the reference's pass over all missing-right cuts first.
        // Its fallback uses the training column, not just this node.
        // Keep the established node-local routing of the smooth losses.
        let right_first = self.residual_leaves && self.bins.has_missing[feature];
        let mut prefix = Stats::default();
        for j in 0..n {
            prefix = prefix.add(hist[j]);
            if hist[j].count == 0 {
                continue;
            }
            let right = suffix[j + 1];
            // Even with every missing row, this and all later cuts leave
            // too few observations on the right.
            if right.count + missing.count < cfg.min_samples_leaf {
                break;
            }
            for move_missing in [false, true] {
                if move_missing && !MISSING_ROWS {
                    break;
                }
                let (a, b) = if !MISSING_ROWS {
                    (prefix, right)
                } else if move_missing {
                    (prefix.add(missing), right)
                } else {
                    (prefix, right.add(missing))
                };
                if a.count.min(b.count) < cfg.min_samples_leaf || a.h.min(b.h) < MIN_HESSIAN {
                    continue;
                }
                let gain = a.score(cfg.l2_regularization) + b.score(cfg.l2_regularization) - base;
                if !gain.is_finite() {
                    return Err("histogram split gain overflow");
                }
                if gain > best.as_ref().map_or(0., |s| s.gain)
                    || (MISSING_ROWS
                        && right_first
                        && !move_missing
                        && best.as_ref().is_some_and(|s| {
                            s.feature == feature && s.missing_left && s.gain == gain
                        }))
                {
                    *best = Some(Split {
                        feature,
                        // If no larger observed bin exists, this is
                        // a pure missingness test, even on new values.
                        bin: if right.count == 0 { n - 1 } else { j },
                        missing_left: if missing.count == 0 && !right_first {
                            a.count > b.count
                        } else {
                            move_missing
                        },
                        gain,
                        children: [a, b],
                    });
                }
            }
        }
        Ok(())
    }
}

pub(super) fn grow(
    bins: &Bins,
    train: &[usize],
    derivatives: &[(f64, f64)],
    options: HistBoostingOptions,
    features: &mut Features,
    residual_leaves: bool,
    mut apply: impl FnMut(&[usize], &mut f64) -> Result<()>,
) -> Result<HistTree> {
    let mut root = Stats::default();
    let mut unit_curvature = train.len() as u64 <= 1 << 53;
    for &i in train {
        let (g, h) = derivatives[i];
        unit_curvature &= h == 1.;
        root = root.add(Stats { g, h, count: 1 });
    }
    let search = Search {
        bins,
        derivatives,
        unit_curvature,
        indicators: bins.thresholds.iter().any(|cuts| cuts.len() == 1),
        options,
        residual_leaves,
    };
    if !root.g.is_finite() || !root.h.is_finite() {
        return Err("histogram derivatives overflow");
    }
    let mut tree = HistTree {
        nodes: vec![HistNode::Leaf {
            value: 0.,
            count: train.len(),
        }],
        depth: 0,
    };
    // Finalize each leaf once, including an unsplit root. Non-smooth losses
    // replace the provisional Newton value with a fitted residual quantile.
    let mut finish = |node: &mut HistNode, ids: &[usize]| {
        let HistNode::Leaf { value, .. } = node else {
            unreachable!("only leaves can be finalized");
        };
        apply(ids, value)
    };
    let Some(split) = search.best(train, root, 0, features)? else {
        finish(&mut tree.nodes[0], train)?;
        return Ok(tree);
    };
    let mut rows = train.to_vec();
    let mut pending = BinaryHeap::from([Pending {
        id: 0,
        rows: 0..rows.len(),
        depth: 0,
        split,
    }]);
    while let Some(Pending {
        id,
        rows: range,
        depth,
        split,
    }) = pending.pop()
    {
        let cuts = &bins.thresholds[split.feature];
        let left = tree.nodes.len();
        tree.nodes[id] = HistNode::Split {
            feature: split.feature,
            threshold: cuts.get(split.bin).copied().unwrap_or(f64::INFINITY),
            missing_left: split.missing_left,
            left,
            gain: split.gain,
        };
        tree.depth = tree.depth.max(depth + 1);
        let full = options.max_leaf_nodes == Some(tree.n_leaves() + 1);
        // Partition even the last split: the disjoint leaf ranges now give
        // the training predictions without another traversal of the tree.
        let mut mid = range.start;
        let col = &bins.columns[split.feature];
        for i in range.clone() {
            let bin = col[rows[i]];
            if bin as usize <= split.bin || (bin == MISSING && split.missing_left) {
                rows.swap(mid, i);
                mid += 1;
            }
        }
        for (stats, part) in split
            .children
            .into_iter()
            .zip([range.start..mid, mid..range.end])
        {
            debug_assert_eq!(stats.count, part.len());
            let value = -stats.g / (stats.h + options.l2_regularization) * options.learning_rate;
            if !value.is_finite() {
                return Err("histogram Newton step overflow");
            }
            let child = tree.nodes.len();
            tree.nodes.push(HistNode::Leaf {
                value,
                count: stats.count,
            });
            if !full
                && let Some(split) = search.best(&rows[part.clone()], stats, depth + 1, features)?
            {
                pending.push(Pending {
                    id: child,
                    rows: part,
                    depth: depth + 1,
                    split,
                });
            } else {
                finish(&mut tree.nodes[child], &rows[part])?;
            }
        }
        if full {
            break;
        }
    }
    // The leaf budget can leave otherwise splittable nodes in the queue.
    for node in pending {
        finish(&mut tree.nodes[node.id], &rows[node.rows])?;
    }
    Ok(tree)
}
