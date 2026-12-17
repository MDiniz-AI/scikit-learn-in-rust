//! LIBSVM-style second-order pair selection. C-SVC and OneClassSVM use
//! one variable per row. Both regressors share a training kernel row
//! between the two sides of the tube. Only NuSVR fixes each side's mass.
use super::{KernelOptions, Result, Rows, Solution, SolverStatus, Variable, Vector, coefficients};

// Match LIBSVM's training precision, including when streaming. Diagonal
// values for pair selection and the prediction expansion remain f64.
fn pack(k: f64) -> f32 {
    k as f32
}

fn initial_scores(rows: &mut Rows<'_, f32>, vars: &[Variable], diagonal: &[f64]) -> Vec<f64> {
    // fill() puts all the initial mass on a prefix of the positive caps.
    let active = vars.partition_point(|v| v.u > 0.);
    let mut scores = vec![0.; vars.len()];
    if active > rows.capacity && rows.capacity > 0 {
        // Bound-to-bound moves often touch each row just once. Keep the
        // cache for coordinates selected again by the pair solver.
        rows.defer = vec![true; vars.len()];
    }
    for (i, v) in vars[..active].iter().enumerate() {
        if active <= rows.capacity {
            // Warm the cache when all these rows can be reused.
            rows.visit(i, pack, |j, k| scores[j] += v.u * f64::from(k));
            continue;
        }
        // Otherwise visit the active triangle once. Earlier rows have
        // already contributed to score i. Finish it in the same order as
        // the full sum, adding Kij to both gradients before discarding it.
        let mut score = scores[i] + v.u * f64::from(pack(diagonal[i]));
        for j in i + 1..active {
            let k = f64::from(pack(rows.entry(i, j)));
            scores[j] += v.u * k;
            score += vars[j].u * k;
        }
        scores[i] = score;
        for (j, s) in scores.iter_mut().enumerate().skip(active) {
            *s += v.u * f64::from(pack(rows.entry(i, j)));
        }
    }
    scores
}

// Each conserved sum gives a separate working interval and KKT level.
// Scores here are derivatives with respect to *signed* coefficients,
// even for the side of the tube with negative coefficients.
#[derive(Clone, Copy)]
struct Interval {
    first: usize,
    low: f64,
    high: f64,
    free: usize,
    sum: f64,
}

impl Interval {
    const EMPTY: Self = Self {
        first: 0,
        low: f64::INFINITY,
        high: f64::NEG_INFINITY,
        free: 0,
        sum: 0.,
    };

    fn include(&mut self, i: usize, v: &Variable, score: f64) {
        // Increase the last available coordinate of minimum gradient.
        if v.u < v.upper && score <= self.low {
            self.low = score;
            self.first = i;
        }
        if v.u > v.lower {
            self.high = self.high.max(score);
            if v.u < v.upper {
                self.sum += score;
                self.free += 1;
            }
        }
    }

    fn level(&self) -> f64 {
        if self.free > 0 {
            self.sum / self.free as f64
        } else if self.low.is_finite() {
            self.low.midpoint(self.high)
        } else {
            self.high // All available mass is at the upper bounds.
        }
    }
}

// A bound variable can be set aside when its gradient is strictly
// outside the current working interval. Swapping from the back preserves
// the reference order for the next working-set tie.
fn shrink(order: &mut [usize], inactive: impl Fn(usize) -> bool) -> usize {
    let mut end = order.len();
    let mut i = 0;
    while i < end {
        if inactive(order[i]) {
            end -= 1;
            while i < end && inactive(order[end]) {
                end -= 1;
            }
            order.swap(i, end);
        }
        i += 1;
    }
    end
}

pub(super) fn solve<const BLOCKS: usize>(
    rows: &mut Rows<'_, f32>,
    vars: &mut [Variable],
    options: KernelOptions,
    shrinking: bool,
    diagonal: Option<&Vector>,
) -> Result<Solution> {
    let n = vars.len();
    let samples = rows.ids.len();
    let diagonal: Vec<_> = (0..samples)
        .map(|i| diagonal.map_or_else(|| rows.entry(i, i), |d| d[rows.ids[i]]))
        .collect();
    debug_assert!(vars.iter().enumerate().all(|(i, v)| v.row == i % samples));
    let block = |i: usize| usize::from(BLOCKS == 2 && i >= samples);
    let mut order: Vec<_> = (0..n).collect();
    let mut scores = if samples == n && vars[0].u > 0. {
        // Only OneClassSVM starts with nonzero sample coefficients.
        initial_scores(rows, vars, &diagonal)
    } else {
        if samples == n {
            // LIBSVM groups the two classes before breaking working-set
            // ties. SVR already has the positive block first.
            order.sort_by_key(|&i| vars[i].lower < 0.);
        }
        // In NuSVR the two initial masses cancel on each row. Applying
        // both kernel products can round away even a constant target.
        vars.iter().map(|v| -v.target).collect()
    };
    let mut candidates: [Vec<f32>; BLOCKS] = std::array::from_fn(|_| vec![0.; samples]);
    let mut n_iter = 0;
    let mut active = n;
    let mut next_shrink = n.min(1000);
    let mut unshrunk = false;
    loop {
        let mut intervals = [Interval::EMPTY; BLOCKS];
        for &k in &order[..active] {
            let (v, score) = (&vars[k], scores[k]);
            if !score.is_finite() {
                return Err("nonfinite kernel gradient; rescale inputs");
            }
            intervals[block(k)].include(k, v, score);
        }
        let violation = intervals.iter().map(|b| b.high - b.low).fold(0., f64::max);
        if !violation.is_finite() {
            return Err("kernel violation overflow");
        }
        if shrinking && n_iter == next_shrink && n_iter < options.max_iter {
            if !unshrunk && violation <= 10. * options.tol {
                active = n;
                unshrunk = true;
            }
            active = shrink(&mut order[..active], |i| {
                let v = &vars[i];
                let b = &intervals[block(i)];
                (v.u >= v.upper && scores[i] < b.low) || (v.u <= v.lower && scores[i] > b.high)
            });
            next_shrink = n_iter.saturating_add(n.min(1000));
            continue;
        }
        let converged = violation < options.tol;
        if (converged || n_iter == options.max_iter) && active < n {
            // We still update the entire gradient, so restoring the
            // excluded coordinates only requires a fresh selection pass.
            // The final offset also needs every bound at a hard limit.
            active = n;
            next_shrink = n_iter.saturating_add(1);
            continue;
        }
        if converged || n_iter == options.max_iter {
            let first = intervals[0].level();
            let (intercept, half_difference) = if BLOCKS == 2 {
                // The two negative levels are the upper and lower edges
                // of the fitted tube at a zero kernel expansion.
                let second = intervals[1].level();
                (-first.midpoint(second), second.midpoint(-first))
            } else {
                (-first, 0.)
            };
            if !intercept.is_finite() || !half_difference.is_finite() {
                return Err("nonfinite kernel intercept; rescale inputs");
            }
            return Ok(Solution {
                coef: coefficients(vars, samples),
                intercept,
                half_difference,
                status: SolverStatus {
                    n_iter,
                    violation,
                    converged,
                },
            });
        }

        for (bounds, row) in intervals.iter().zip(&mut candidates) {
            if bounds.high > bounds.low {
                rows.visit(vars[bounds.first].row, pack, |j, k| row[j] = k);
            }
        }
        // A nu step must stay on one side. Compare decreases across
        // both sides in active order, including after shrinking swaps.
        let mut best = None;
        let mut gain = -1.;
        for &j in &order[..active] {
            let v = &vars[j];
            let bounds = &intervals[block(j)];
            let gap = scores[j] - bounds.low;
            if v.u <= v.lower || gap <= 0. {
                continue;
            }
            let first = vars[bounds.first].row;
            let cross = f64::from(candidates[block(j)][v.row]);
            let curvature = diagonal[first] + diagonal[v.row] - 2. * cross;
            if !curvature.is_finite() {
                return Err("kernel curvature overflow; rescale inputs");
            }
            // A small positive denominator ranks indefinite directions.
            // The actual step below uses the exact feasible interval.
            let decrease = gap * gap / if curvature > 0. { curvature } else { 1e-12 };
            if decrease >= gain {
                gain = decrease;
                best = Some((j, gap, curvature));
            }
        }
        let (j, gap, curvature) = best.ok_or("no improving kernel pair")?;
        let i = intervals[block(j)].first;
        let row = &candidates[block(j)];
        let (a, b) = (vars[i].u, vars[j].u);
        let (cap, floor) = (vars[i].upper, vars[j].lower);
        // Clip against the rounded pair sum, as in LIBSVM. Even a single
        // representable value above the cap leaves a free coefficient;
        // snapping it to zero can change the next working set and offset.
        let sum = a + b;
        let step = if curvature > 0. {
            gap / curvature
        } else {
            f64::INFINITY
        };
        (vars[i].u, vars[j].u) = if sum > cap + floor && a + step > cap {
            (cap, sum - cap)
        } else if sum <= cap + floor && b - step < floor {
            (sum - floor, floor)
        } else {
            (a + step, b - step)
        };
        let (di, dj) = (vars[i].u - a, vars[j].u - b);
        if di == 0. && dj == 0. {
            return Err("kernel pair step below floating-point resolution");
        }
        rows.visit(vars[j].row, pack, |k, v| {
            let (left, right) = (f64::from(row[k]), f64::from(v) * dj);
            // The arm64 reference contracts the first multiply into the
            // addition. The x86-64 wheel rounds both products separately.
            let change = if cfg!(target_arch = "aarch64") {
                left.mul_add(di, right)
            } else {
                left * di + right
            };
            scores[k] += change;
            if samples != n {
                // Update both gradients separately. Reconstructing the
                // second from the first loses the rounding at y ± epsilon.
                scores[samples + k] += change;
            }
        });
        n_iter += 1;
    }
}
