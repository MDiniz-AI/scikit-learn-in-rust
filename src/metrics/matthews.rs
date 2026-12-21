use crate::{Labels, Result, Vector, sample_weight};
use std::collections::BTreeMap;

// Cancel equal weights on different labels (weighted majority vote).
// A label with more than half the mass must survive. If there isn't
// one, any reference label keeps the variance well conditioned.
#[derive(Default)]
struct Reference {
    label: usize,
    mass: f64,
}

impl Reference {
    fn add(&mut self, label: usize, weight: f64) {
        if label == self.label {
            self.mass += weight;
        } else if weight > self.mass {
            self.label = label;
            self.mass = weight - self.mass;
        } else {
            self.mass -= weight;
        }
    }
}

/// Binary or multiclass Matthews correlation with O(distinct labels) storage.
/// A constant target or prediction scores zero. Weights must be finite,
/// nonnegative and not all zero.
pub fn matthews_corrcoef(
    actual: &Labels,
    predicted: &Labels,
    weights: Option<&Vector>,
) -> Result<f64> {
    if actual.is_empty() || actual.len() != predicted.len() {
        return Err("expected two nonempty vectors of equal length");
    }
    sample_weight::check(weights, actual.len(), sample_weight::Rules::POSITIVE)?;
    let peak = weights.map_or(1., |w| w.iter().copied().fold(0., f64::max));
    let rows = || {
        actual
            .iter()
            .zip(predicted)
            .enumerate()
            .map(|(i, (&a, &p))| (a, p, weights.map_or(1., |w| w[i])))
    };
    let (mut left, mut right) = (Reference::default(), Reference::default());
    let mut total = 0.;
    for (a, p, w) in rows() {
        let w = w / peak;
        left.add(a, w);
        right.add(p, w);
        total += w;
    }

    // Correlation is translation invariant. Shift the implicit one-hot
    // vectors by e_i and e_j so the reference pair contributes zeros.
    // Scale the remaining weights independently to retain tiny minorities.
    let (i, j) = (left.label, right.label);
    let shifted = || rows().filter(|&(a, p, _)| a != i || p != j);
    let unit = weights.map_or(1., |_| shifted().map(|(_, _, w)| w).fold(0., f64::max));
    if unit == 0. {
        return Ok(0.);
    }
    let mut sums = BTreeMap::<usize, (f64, f64)>::new();
    let (mut x, mut y, mut xy) = (0., 0., 0.);
    for (a, p, w) in shifted() {
        let w = w / unit;
        if a != i {
            x += w;
            sums.entry(a).or_default().0 += w;
        }
        if p != j {
            y += w;
            sums.entry(p).or_default().1 += w;
        }
        // (e_a - e_i) · (e_p - e_j)
        xy += w * (f64::from(a == p) + f64::from(i == j) - f64::from(a == j) - f64::from(i == p));
    }
    sums.entry(i).or_default().0 = -x;
    sums.entry(j).or_default().1 = -y;
    let (mut xx, mut yy, mut cross) = (0., 0., 0.);
    for &(a, p) in sums.values() {
        xx += a * a;
        yy += p * p;
        cross += a * p;
    }
    // Each nonzero shifted vector has squared length two. Keep the total
    // as a multiplier so small unweighted counts stay exact until sqrt.
    let centered = |moment: f64, dot: f64| moment * total - dot * (unit / peak);
    let norm = (centered(2. * x, xx) * centered(2. * y, yy)).sqrt();
    if norm == 0. {
        return Ok(0.);
    }
    Ok((centered(xy, cross) / norm).clamp(-1., 1.))
}
