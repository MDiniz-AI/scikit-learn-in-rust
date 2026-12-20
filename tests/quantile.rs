use sklearn_rust::{
    Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::QuantileRegressor,
};

#[test]
fn dual_certificate_bounds_every_competing_fit() -> Result<()> {
    for (n, p) in [(91, 7), (15, 27)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            if (i + j) % 3 == 0 {
                0.
            } else {
                ((i + 4) as f64 * (j + 1) as f64 * 0.073).cos()
            }
        });
        let csr = Features::from(&x).to_csr()?;
        let y = &x.column(2) * 1.3 - &x.column(4) * 2.
            + Vector::from_shape_fn(n, |i| 2. + 0.2 * (i as f64 * 3.2).cos());
        let w = Vector::from_shape_fn(n, |i| (i % 6) as f64);
        let normalized = &w / w.sum();
        for (q, alpha, bias) in [(0.13, 0., true), (0.5, 0.03, false), (0.78, 0.013, true)] {
            let cfg = QuantileRegressor {
                fit_intercept: bias,
                ..QuantileRegressor::new().with_quantile(q).with_alpha(alpha)
            };
            let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
            assert!(fit.converged && fit.max_violation <= cfg.tol);
            let dense = cfg.fit_with_sample_weight(&x, &y, &(&w * 8.))?;
            assert_eq!(dense.coef, fit.coef);
            assert_eq!(dense.intercept, fit.intercept);
            let residual = &y - &fit.predict(&x)?;
            let primal = normalized.dot(&residual.mapv(|r| (q * r).max((q - 1.) * r)))
                + alpha * fit.coef.mapv(f64::abs).sum();
            assert!((primal - fit.objective).abs() < 1e-10);
            // Check the dual inequalities independently of the pivot rules.
            for (&u, &weight) in fit.dual.iter().zip(&normalized) {
                assert!(u >= (q - 1.) * weight - 1e-9 && u <= q * weight + 1e-9);
            }
            assert!(x.t().dot(&fit.dual).iter().all(|v| v.abs() <= alpha + 1e-9));
            if bias {
                assert!(fit.dual.sum().abs() < 1e-9);
            } else {
                assert_eq!(fit.intercept, 0.);
            }
            assert!((primal - y.dot(&fit.dual)).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
fn repeated_rows_collinear_slopes_and_zero_residuals() -> Result<()> {
    let x = Matrix::from_shape_fn((91, 3), |(i, j)| (i % 7) as f64 * j as f64);
    let mut y = &x.column(1) * 3. - 6.;
    y[0] = 1e6;
    y[2] = -1e6;
    for q in [0.1, 0.5, 0.9] {
        let fit = QuantileRegressor::new()
            .with_quantile(q)
            .with_alpha(0.01)
            .fit(&x, &y)?;
        assert!(fit.converged);
        assert!((fit.intercept + 6.).abs() < 1e-9);
        assert!((fit.coef[2] - 1.5).abs() < 1e-9);
        assert!((fit.objective - y.dot(&fit.dual)).abs() < 1e-8);
    }
    Ok(())
}

#[test]
fn a_sparse_signal_does_not_require_a_dense_design_or_gram() -> Result<()> {
    let (n, p) = (20_001, 100_000);
    let values: Vec<_> = (0..n).map(|i| (i % 11) as f64 - 5.).collect();
    let y = Vector::from_iter(values.iter().map(|&v| 5. - 2. * v));
    let x = CsrMatrix::new((n, p), (0..=n).collect(), vec![p - 1; n], values)?;
    let model = QuantileRegressor::new().with_alpha(0.1).fit(&x, &y)?;
    assert!(model.converged);
    assert!(model.n_iter < 20, "unexpected pivots: {}", model.n_iter);
    assert!((model.objective - y.dot(&model.dual)).abs() < 1e-9);
    assert!((model.intercept - 5.).abs() < 1e-8 && (model.coef[p - 1] + 2.).abs() < 1e-8);
    Ok(())
}

#[test]
fn disjoint_indicators_match_the_best_breakpoint_and_dual_bound() -> Result<()> {
    // Columns 0 and 1 have opposite signs; column 2 has ties at zero.
    // Include an explicit zero, an empty row and a zero-mass column.
    let x = CsrMatrix::new(
        (12, 5),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 11, 12],
        vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 2, 3],
        vec![1., 1., 1., 1., 1., 1., 1., 1., 1., 0., 1., 1.],
    )?;
    let y = array![1., -2., 0., 4., -7., -5., 4., -9., 0., 6., -13., 20.];
    let w = array![2., 1., 1., 3., 2., 1., 1., 3., 1., 2., 4., 0.];
    let dense = x.to_dense();
    let mass = &w / w.sum();
    for (q, alpha) in [(0.1, 0.), (0.5, 0.), (0.75, 0.03), (0.95, 0.2)] {
        let cfg = QuantileRegressor {
            fit_intercept: false,
            ..QuantileRegressor::new().with_quantile(q).with_alpha(alpha)
        };
        let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
        assert!(fit.converged && fit.max_violation <= cfg.tol);
        assert_eq!((fit.intercept, fit.coef[3], fit.coef[4]), (0., 0., 0.));
        assert_eq!(cfg.fit_with_sample_weight(&dense, &y, &w)?.coef, fit.coef);
        let corr = dense.t().dot(&fit.dual);
        assert!(corr.iter().all(|c| c.abs() <= alpha + 1e-12));
        for (&u, &weight) in fit.dual.iter().zip(&mass) {
            assert!(((q - 1.) * weight - 1e-14..=q * weight + 1e-14).contains(&u));
        }
        let loss = |i: usize, b: f64| {
            let r = y[i] - b;
            mass[i] * (q * r).max((q - 1.) * r)
        };
        let mut optimum = loss(10, 0.);
        for (j, col) in dense.columns().into_iter().enumerate() {
            let cost = |b: f64| {
                let errors = col.iter().enumerate().map(|(i, x)| x * loss(i, b));
                alpha * b.abs() + errors.sum::<f64>()
            };
            let best = y.iter().copied().map(cost).fold(cost(0.), f64::min);
            assert!((cost(fit.coef[j]) - best).abs() < 1e-12);
            optimum += best;
        }
        assert!((fit.objective - optimum).abs() < 1e-12);
        assert!((y.dot(&fit.dual) - optimum).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn a_pivot_limit_uses_global_gain_even_for_disjoint_columns() -> Result<()> {
    let x = array![[1., 0.], [0., 1.], [0., 1.], [0., 1.]];
    let y = array![99., 2., 3., 4.];
    let cfg = QuantileRegressor {
        fit_intercept: false,
        max_iter: 1,
        ..QuantileRegressor::new().with_alpha(0.)
    };
    let fit = cfg.fit(&x, &y)?;
    assert!(!fit.converged && fit.n_iter == 1);
    assert_eq!(fit.coef, array![0., 3.]);
    let full = QuantileRegressor { max_iter: 2, ..cfg }.fit(&x, &y)?;
    assert!(full.converged && full.n_iter == 2);
    assert_eq!(full.coef, array![99., 3.]);
    Ok(())
}

#[test]
fn invalid_inputs_and_iteration_limit() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [4.]];
    let y = array![2., 4., 6., 8., 10.];
    let cfg = QuantileRegressor {
        max_iter: 1,
        ..QuantileRegressor::new().with_alpha(0.)
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.n_iter, 1);
    assert!(!fit.converged && fit.max_violation > cfg.tol);
    for q in [0., 1., f64::NAN] {
        assert!(cfg.with_quantile(q).fit(&x, &y).is_err());
    }
    assert!(cfg.with_alpha(-1.).fit(&x, &y).is_err());
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(5))
            .is_err()
    );
    Ok(())
}
