//! Weighted thresholds. Keep the integer reductions for unweighted rankings.
use crate::{
    Labels, Result, Vector,
    sample_weight::{self, Rules},
};

struct Ranking {
    rows: Vec<(f64, usize, f64)>,
    scale: [f64; 2],
}

impl Ranking {
    fn new(actual: &Labels, scores: &Vector, weights: &Vector, positive: usize) -> Result<Self> {
        sample_weight::check(Some(weights), actual.len(), Rules::POSITIVE)?;
        let mut rows = Vec::with_capacity(actual.len());
        let mut scale = [0_f64; 2];
        for ((&label, &score), &weight) in actual.iter().zip(scores).zip(weights) {
            if weight > 0. {
                let class = usize::from(label == positive);
                scale[class] = scale[class].max(weight);
                rows.push((score, class, weight));
            }
        }
        rows.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        Ok(Self { rows, scale })
    }

    fn thresholds(&self) -> impl Iterator<Item = &[(f64, usize, f64)]> {
        // Signed zeros sort next to each other and belong to the same tie.
        self.rows.chunk_by(|a, b| a.0 == b.0)
    }
}

/// Non-interpolated average precision for 0/1 labels and finite scores.
/// Weights must be finite, nonnegative and not all zero. Returns zero
/// when label 1 has no mass. Ties enter together, including signed zeros.
pub fn average_precision_score_with_sample_weight(
    actual: &Labels,
    scores: &Vector,
    weights: &Vector,
) -> Result<f64> {
    super::average_precision::validate(actual, scores)?;
    let ranking = Ranking::new(actual, scores, weights, 1)?;
    if ranking.scale[1] == 0. {
        return Ok(0.);
    }
    let (mut weighted, mut positives) = (0., 0.);
    let mut selected = [0.; 2];
    let mut scale = 0.;
    for group in ranking.thresholds() {
        let mut added = 0.;
        for &(_, class, weight) in group {
            // Precision needs a common scale, but only for the rows seen
            // so far: a huge low-scoring negative cannot erase an early hit.
            if weight > scale {
                selected = selected.map(|v| v * (scale / weight));
                scale = weight;
            }
            selected[class] += weight / scale;
            if class == 1 {
                added += weight / ranking.scale[1];
            }
        }
        positives += added;
        weighted += added * (selected[1] / (selected[0] + selected[1]));
    }
    Ok(weighted / positives)
}

/// Probability that a draw from the higher label outranks a draw from
/// the lower one, with half credit for ties. Both classes require positive
/// mass. Individual weights must be finite and nonnegative.
pub fn roc_auc_score_with_sample_weight(
    actual: &Labels,
    scores: &Vector,
    weights: &Vector,
) -> Result<f64> {
    let positive = super::binary_ranking::auc_positive(actual, scores)?;
    let ranking = Ranking::new(actual, scores, weights, positive)?;
    if ranking.scale.contains(&0.) {
        return Err("ROC AUC requires positive weight in both classes");
    }
    // Rescaling each class independently cancels in the pair ratio.
    // Products of the original weights could overflow or underflow.
    let (mut wins, mut negatives, mut positives) = (0., 0., 0.);
    for group in ranking.thresholds() {
        let mut mass = [0.; 2];
        for &(_, class, weight) in group {
            mass[class] += weight / ranking.scale[class];
        }
        wins += mass[0] * (positives + 0.5 * mass[1]);
        positives += mass[1];
        negatives += mass[0];
    }
    Ok((wins / (positives * negatives)).min(1.))
}
