//! Losses for one observed class per row. No one-hot target matrix is needed.
use crate::{
    Labels, Matrix, Result, Vector,
    sample_weight::{self, Rules},
};

/// How to score a probability matrix with [`probability_loss`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProbabilityLoss {
    /// Negative natural log of the observed class probability. Use
    /// `f64::EPSILON` for double precision. `normalize=false` returns a sum.
    Log { epsilon: f64, normalize: bool },
    /// Mean sum of squared errors across classes. Halving gives the
    /// conventional binary Brier loss when the two columns sum to one.
    Brier { scale_by_half: bool },
}

/// Score probabilities in class-index order. A single column denotes the
/// probability of class 1 for a binary target. Every entry must be finite
/// and in `[0, 1]`; the caller is responsible for row normalization.
///
/// Weights must be nonnegative with finite total mass. Only an unnormalized
/// sum accepts all-zero weights. Zero-weight rows are still validated.
pub fn probability_loss(
    actual: &Labels,
    probabilities: &Matrix,
    weights: Option<&Vector>,
    loss: ProbabilityLoss,
) -> Result<f64> {
    let (n, p) = probabilities.dim();
    if n == 0 || p == 0 || n != actual.len() {
        return Err("expected one nonempty probability row per label");
    }
    if let ProbabilityLoss::Log { epsilon, .. } = loss
        && !(epsilon > 0. && epsilon < 0.5)
    {
        return Err("expected a clipping threshold between zero and one half");
    }
    let normalize = !matches!(
        loss,
        ProbabilityLoss::Log {
            normalize: false,
            ..
        }
    );
    let mass = sample_weight::check(
        weights,
        n,
        Rules {
            zero_mass: !normalize,
            ..Rules::FINITE_MASS
        },
    )?;
    let mut total = 0.;
    let mut correction = 0.;
    for (i, (&class, row)) in actual.iter().zip(probabilities.rows()).enumerate() {
        if class >= p.max(2) {
            return Err("class index exceeds the number of probability columns");
        }
        if row.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err("expected finite probabilities in [0, 1]");
        }
        let value = match loss {
            ProbabilityLoss::Log { epsilon, .. } => {
                let observed = match (p, class) {
                    (1, 0) => 1. - row[0],
                    (1, 1) => row[0],
                    _ => row[class],
                };
                -observed.clamp(epsilon, 1. - epsilon).ln()
            }
            ProbabilityLoss::Brier { scale_by_half } => {
                let error = if p == 1 {
                    2. * (row[0] - class as f64).powi(2)
                } else {
                    row.iter()
                        .enumerate()
                        .map(|(j, &v)| (v - f64::from(j == class)).powi(2))
                        .sum()
                };
                if scale_by_half { error * 0.5 } else { error }
            }
        };
        // Normalize before the product: a valid mean can have a sum
        // outside the range of f64. Compensate the ordered reduction.
        let w = weights.map_or(1., |v| v[i]);
        let term = if normalize { w / mass } else { w } * value;
        let delta = term - correction;
        let next = total + delta;
        correction = (next - total) - delta;
        total = next;
    }
    if !total.is_finite() {
        return Err("probability loss overflow");
    }
    Ok(total)
}
