//! Non-smooth objectives use unit curvature for split selection, then fit
//! the step to the original residuals in each finalized leaf.
use crate::{Result, Vector, preprocessing::quantiles};

/// Objective for [`super::HistGradientBoostingRegressor::fit_with_loss`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HistRegressionLoss {
    /// Half squared error. The ordinary `fit` methods use this loss.
    #[default]
    SquaredError,
    /// Absolute error. The baseline and leaf steps are medians.
    AbsoluteError,
    /// Pinball loss at a probability strictly between zero and one.
    Quantile(f64),
}

impl HistRegressionLoss {
    /// Return the loss and the gradient used to choose splits.
    pub(super) fn evaluate(self, error: f64) -> (f64, f64) {
        // At a tie scikit-learn takes the same derivative as an underprediction.
        let gradient = match self {
            Self::SquaredError => return (0.5 * error * error, error),
            Self::AbsoluteError if error > 0. => 1.,
            Self::AbsoluteError => -1.,
            Self::Quantile(q) if error > 0. => 1. - q,
            Self::Quantile(q) => -q,
        };
        // Pinball gradients take just two values. Match the reference's
        // float32 split inputs so regrouping them into different bins
        // doesn't break a gain tie. Keep loss, weights and sums in f64.
        (gradient * error, f64::from(gradient as f32))
    }
}

enum Scratch<'a> {
    Plain(Vec<f64>),
    Weighted(&'a Vector, Vec<(f64, f64)>),
}

/// Reuse the baseline workspace across leaves and stages. Even explicit
/// unit weights select an inverse-CDF rank rather than interpolation.
pub(super) struct Residuals<'a> {
    y: &'a Vector,
    q: f64,
    scratch: Scratch<'a>,
}

impl<'a> Residuals<'a> {
    pub fn new(
        y: &'a Vector,
        weights: Option<&'a Vector>,
        loss: HistRegressionLoss,
    ) -> Result<Option<Self>> {
        let q = match loss {
            HistRegressionLoss::SquaredError => return Ok(None),
            HistRegressionLoss::AbsoluteError => 0.5,
            // Both NumPy and sklearn's weighted percentile take percentages.
            HistRegressionLoss::Quantile(q) if q > 0. && q < 1. => 100. * q / 100.,
            _ => return Err("quantile must be strictly between 0 and 1"),
        };
        let scratch = match weights {
            None => Scratch::Plain(Vec::new()),
            Some(w) => Scratch::Weighted(w, Vec::new()),
        };
        Ok(Some(Self { y, q, scratch }))
    }

    pub fn step(&mut self, rows: &[usize], score: impl Fn(usize) -> f64) -> Result<f64> {
        let residual = |i: usize| self.y[i] - score(i);
        let step = match &mut self.scratch {
            Scratch::Plain(values) => {
                values.clear();
                values.extend(rows.iter().copied().map(residual));
                interpolate(values, self.q)
            }
            Scratch::Weighted(w, pairs) => {
                pairs.clear();
                pairs.extend(
                    rows.iter()
                        .filter(|&&i| w[i] > 0.)
                        .map(|&i| (residual(i), w[i])),
                );
                if pairs.is_empty() {
                    return Err("zero training weight");
                }
                quantiles::sort_cdf(pairs);
                quantiles::weighted(pairs, self.q, false)
            }
        };
        if !step.is_finite() {
            return Err("histogram residual overflow");
        }
        Ok(step)
    }
}

// One linear-time selection and the maximum of its lower partition give
// the two neighboring order statistics. No full sort per unweighted leaf.
fn interpolate(values: &mut [f64], q: f64) -> f64 {
    let rank = q * (values.len() - 1) as f64;
    let (lower, &mut b, _) = values.select_nth_unstable_by(rank.ceil() as usize, f64::total_cmp);
    let t = rank.fract();
    if t == 0. {
        return b;
    }
    let a = lower.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if q == 0.5 {
        a.midpoint(b)
    } else if t < 0.5 {
        a + (b - a) * t
    } else {
        b - (b - a) * (1. - t)
    }
}
