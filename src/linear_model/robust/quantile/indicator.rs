//! With no intercept and at most one unit entry per row, moving one
//! coefficient cannot change any other column's correlation. The active
//! basis is a permutation of the identity: each column needs at most one
//! pivot, even with a penalty or repeated targets.
use super::{Kink, LinearModel, Problem, QuantileFit, Term, Vector, crossing};

impl Problem<'_> {
    pub(super) fn indicators(&self) -> Option<QuantileFit> {
        let (n, p) = self.x.shape();
        let mut groups = vec![Vec::new(); p];
        for (i, &w) in self.w.iter().enumerate() {
            if w == 0. {
                continue;
            }
            let mut column = None;
            let mut valid = true;
            self.x.visit(i, |j, v| {
                if v != 0. {
                    valid &= v == 1. && column.is_none();
                    column = Some(j);
                }
            });
            if !valid {
                return None;
            }
            if let Some(j) = column {
                groups[j].push(i);
            }
        }

        let q = self.cfg.quantile;
        let alpha = self.cfg.alpha;
        let endpoint = |i: usize, positive| self.w[i] * if positive { q } else { q - 1. };
        let mut dual = Vector::from_shape_fn(n, |i| endpoint(i, self.y[i] >= 0.));
        let mut coef = Vector::zeros(p);
        let mut events = Vec::new();
        let mut n_iter = 0;
        let mut violation = 0_f64;
        for (j, rows) in groups.into_iter().enumerate() {
            let sum = |u: &Vector| rows.iter().map(|&i| u[i]).sum::<f64>();
            let corr = sum(&dual);
            let gain = corr.abs() - alpha;
            if gain <= self.cfg.tol {
                violation = violation.max(gain);
                continue;
            }
            // A truncated fit depends on the global pivot order.
            if n_iter == self.cfg.max_iter {
                return None;
            }
            n_iter += 1;
            let positive = corr > 0.;
            events.clear();
            for &i in &rows {
                if (self.y[i] >= 0.) == positive {
                    events.push(Kink {
                        term: Term::Residual(i),
                        step: self.y[i].abs(),
                        jump: self.w[i],
                    });
                }
            }
            let pivot = crossing(&mut events, gain - 0.5 * self.cfg.tol).ok()?;
            let Term::Residual(k) = pivot.term else {
                return None;
            };
            coef[j] = self.y[k];
            // Crossed rows switch endpoints. Order exact ties by row ID,
            // leaving one free subgradient to balance this column.
            for event in &events {
                if event.compare(&pivot).is_lt()
                    && let Term::Residual(i) = event.term
                {
                    dual[i] = endpoint(i, !positive);
                }
            }
            dual[k] = 0.;
            let target = alpha * corr.signum();
            dual[k] = (target - sum(&dual)).clamp(endpoint(k, false), endpoint(k, true));
            violation = violation.max((target - sum(&dual)).abs());
        }
        let mut objective = alpha * coef.iter().map(|v| v.abs()).sum::<f64>();
        for (i, &w) in self.w.iter().enumerate() {
            if w > 0. {
                let mut r = self.y[i];
                self.x.visit(i, |j, v| r -= v * coef[j]);
                objective += w * r * if r >= 0. { q } else { q - 1. };
            }
        }
        let gap = (objective - self.y.dot(&dual)).abs();
        (objective.is_finite()
            && violation <= self.cfg.tol
            && gap <= self.cfg.tol * (1. + objective))
            .then_some(QuantileFit {
                model: LinearModel {
                    coef,
                    intercept: 0.,
                },
                n_iter,
                converged: true,
                objective,
                dual,
                max_violation: violation,
            })
    }
}
