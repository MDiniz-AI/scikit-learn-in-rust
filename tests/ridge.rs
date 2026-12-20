use sklearn_rust::{
    Axis, Matrix, Result, Vector, array,
    csr::{CsrMatrix, Features},
    linear_model::{
        MultiLinearModel, Ridge, RidgeCV, RidgeClassifier, RidgeClassifierCV, RidgeDecision,
    },
    model_selection::Split,
};

#[test]
fn large_dense_ridge_responses_keep_class_order_and_agree_with_fallbacks() -> Result<()> {
    let x = Matrix::from_shape_fn((1024, 128), |(i, j)| ((i + j) % 7) as f64 / 8.);
    let coef = Matrix::from_shape_fn(
        (16, 128),
        |(k, j)| {
            if k < 2 { (j % 3) as f64 / 8. } else { -1. }
        },
    );
    let fit = RidgeDecision {
        model: MultiLinearModel {
            coef,
            intercept: Vector::zeros(16),
        },
        classes: (10..26).collect(),
    };
    let want = x.dot(&fit.model.coef.t()) + &fit.model.intercept;
    assert_eq!(fit.decision_function(&x)?, want);
    assert!(fit.predict(&x)?.iter().all(|&label| label == 10));

    let column_major = x.t().as_standard_layout().into_owned().reversed_axes();
    assert_eq!(fit.decision_function(&column_major)?, want);
    let small = x.slice(ndarray::s![..32, ..]).to_owned();
    let sparse = Features::from(&small).to_csr()?;
    assert_eq!(
        fit.decision_function(&sparse)?,
        want.slice(ndarray::s![..32, ..])
    );
    Ok(())
}

#[test]
fn tall_signed_margins_match_weighted_svd_and_weak_penalty_fallback() -> Result<()> {
    // Two identical columns, a constant and a partial final block. The
    // single-response fits take the dense SVD path independently.
    let x = Matrix::from_shape_fn((523, 9), |(i, j)| match j {
        0 | 1 => (i % 13) as f64,
        2 => 1.,
        _ => ((i * j) as f64).sin(),
    });
    let y = sklearn_rust::Labels::from_shape_fn(x.nrows(), |i| [4, 19, 51][i % 3]);
    let signed = Matrix::from_shape_fn((x.nrows(), 3), |(i, j)| if i % 3 == j { 1. } else { -1. });
    let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64 / 3.);
    for intercept in [true, false] {
        for alpha in [2., 1e-12, 0.] {
            let fit = RidgeClassifier {
                fit_intercept: intercept,
                ..RidgeClassifier::new(alpha)
            }
            .fit_with_sample_weight(&x, &y, &weights)?;
            let cfg = Ridge::new(alpha);
            let joint = cfg.solve(&x, signed.view(), Some(&weights), intercept)?;
            if alpha < 1e-10 {
                assert_eq!(
                    fit.model.coef, joint.coef,
                    "alpha={alpha}, intercept={intercept}"
                );
            }
            let margins = fit.decision_function(&x)?;
            for (j, target) in signed.columns().into_iter().enumerate() {
                let control =
                    cfg.solve(&x, target.insert_axis(Axis(1)), Some(&weights), intercept)?;
                let gap = &margins.column(j) - &control.predict(&x)?.column(0);
                assert!(gap.iter().all(|v| v.abs() < 1e-10));
                let slope = &joint.coef.row(j) - &control.coef.row(0);
                assert!(
                    slope.iter().all(|v| v.abs() < 1e-10),
                    "alpha={alpha}, intercept={intercept}, target={j}: {slope:?}"
                );
                assert!((joint.coef[[j, 0]] - joint.coef[[j, 1]]).abs() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn tall_weighted_blocks_match_the_diagonal_ridge_solution() -> Result<()> {
    let p = 128;
    let n = 4 * p + 1;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    let x = Matrix::from_shape_fn((p, n), |(j, i)| {
        1024. + if i / 4 == j { sign(i) } else { 0. }
    })
    .reversed_axes();
    let w = Vector::from_shape_fn(n, |i| if i % 4 < 2 { 1. } else { 2. });
    let slopes = Matrix::from_shape_fn((2, p), |(k, j)| ((j + 3 * k) % 7) as f64 - 3.);
    let y = Matrix::from_shape_fn((n, 2), |(i, k)| {
        let signal = if i < 4 * p {
            sign(i) * slopes[[k, i / 4]]
        } else {
            0.
        };
        8. + k as f64 + signal
    });
    // After weighted centering the columns are orthogonal with norm² = 6.
    // With alpha=2, each slope is shrunk by 6/(6+2). The last row has no
    // centered predictors and forces a partial final block.
    let model = Ridge::new(2.).solve(&x, y.view(), Some(&w), true)?;
    let delta = &model.coef - &(&slopes * 0.75);
    assert!(delta.iter().all(|v| v.abs() < 1e-10));
    let predicted = model.predict(&x)?;
    assert!((predicted[[n - 1, 0]] - 8.).abs() < 1e-9);
    assert!((predicted[[n - 1, 1]] - 9.).abs() < 1e-9);
    Ok(())
}

#[test]
fn wide_prediction_checks_the_result_after_adding_each_intercept() -> Result<()> {
    let mut model = MultiLinearModel {
        coef: Matrix::ones((17, 1)),
        intercept: Vector::zeros(17),
    };
    model.intercept[16] = f64::MAX;
    let x = array![[0.], [f64::MAX]];
    let csr = Features::from(&x).to_csr()?;
    assert!(model.predict(&x).is_err());
    assert!(model.predict(&csr).is_err());
    model.intercept.invert_axis(Axis(0));
    assert!(model.predict(&x).is_err());
    model.intercept[0] = -f64::MAX;
    assert_eq!(model.predict(&x)?[[1, 0]], 0.);
    Ok(())
}

#[test]
fn many_ridge_targets_match_weighted_slopes_with_strided_responses() -> Result<()> {
    // Each feature has 16 groups of four observations with weights
    // 1, 1, 2, 2 and opposite signs. Its squared norm is 96. The short
    // final block includes an ignored extreme row and two zero signals.
    let (p, k) = (48, 23);
    let n = 16 * 4 * p + 3;
    let weights = Vector::from_shape_fn(n, |i| match i % 4 {
        _ if i == n - 1 => 0.,
        0 | 1 => 1.,
        _ => 2.,
    });
    let slope = |j: usize, t: usize| ((3 * t + j) % 11) as f64 - 5.;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    for intercept in [false, true] {
        let base = if intercept { 1024. } else { 0. };
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            if i == n - 1 {
                f64::MAX
            } else if i < n - 3 && i / 4 % p == j {
                base + sign(i)
            } else {
                base
            }
        });
        let y = Matrix::from_shape_fn((k, n), |(t, i)| {
            if i == n - 1 {
                -f64::MAX
            } else if i < n - 3 {
                base + sign(i) * slope(i / 4 % p, t)
            } else {
                base
            }
        });
        let fit = Ridge::new(32.).solve(&x, y.t(), Some(&weights), intercept)?;
        for ((t, j), &v) in fit.coef.indexed_iter() {
            assert!((v - 0.75 * slope(j, t)).abs() < 1e-11);
        }
        let mut query = x;
        query.row_mut(n - 1).fill(base);
        let pred = fit.predict(&query)?;
        assert_eq!(pred.dim(), (n, k));
        for ((i, t), &v) in pred.indexed_iter() {
            let signal = if i < n - 3 { y[[t, i]] - base } else { 0. };
            assert!((v - (base + 0.75 * signal)).abs() < 1e-9);
        }
        query[[n - 1, p - 1]] = f64::NAN;
        assert!(fit.predict(&query).is_err());
        query[[n - 1, p - 1]] = f64::MAX;
        assert!(fit.predict(&query).is_err());
    }
    Ok(())
}

#[test]
fn weighted_ridge_obeys_normal_equations_on_both_designs() -> Result<()> {
    let x = Matrix::from_shape_fn((43, 6), |(i, j)| match j {
        0 | 1 => (i % 5) as f64,
        2 => 1.,
        _ => ((i * j) as f64).cos(),
    });
    let y = Matrix::from_shape_fn((43, 3), |(i, j)| (i as f64 + 2. * j as f64).sin() + 4.);
    let w = Vector::from_shape_fn(43, |i| (i % 7) as f64);
    let csr = Features::from(&x).to_csr()?;
    for intercept in [false, true] {
        for a in [0.1, 3., 500.] {
            let cfg = Ridge::new(a);
            let dense = cfg.solve(&x, y.view(), Some(&w), intercept)?;
            let sparse = cfg.solve(&csr, y.view(), Some(&w), intercept)?;
            assert!((&dense.coef - &sparse.coef).mapv(f64::abs).sum() < 1e-8);
            let residual = (dense.predict(&x)? - &y) * w.view().insert_axis(Axis(1));
            let gradient = residual.t().dot(&x) + a * dense.coef;
            assert!(gradient.mapv(f64::abs).sum() < 1e-9);
            if intercept {
                assert!(residual.sum_axis(Axis(0)).mapv(f64::abs).sum() < 1e-10);
            }
        }
    }
    Ok(())
}

#[test]
fn ridge_margins_handle_noncontiguous_labels_and_binary_ties() -> Result<()> {
    let x = array![[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]];
    let y = array![8, 8, 99, 99];
    let fit = RidgeClassifier::default().fit(&x, &y)?;
    assert_eq!(fit.model.coef.dim(), (1, 2));
    assert_eq!(fit.predict(&array![[0., 0.], [0.01, 0.]])?, array![8, 99]);
    let x = array![[-1., -1.], [1., -1.], [0., 2.], [0., 2.], [0., 2.]];
    let csr = Features::from(&x).to_csr()?;
    let y = array![97, 41, 3, 3, 3];
    let cfg = RidgeClassifier {
        balanced: true,
        ..Default::default()
    };
    let fit = cfg.fit(&csr, &y)?;
    assert_eq!(fit.classes, [3, 41, 97]);
    assert_eq!(fit.predict(&x)?, y);
    let w = array![5. / 3., 5. / 3., 5. / 9., 5. / 9., 5. / 9.];
    let other = RidgeClassifier::default().fit_with_sample_weight(&x, &y, &w)?;
    assert!((&fit.model.coef - &other.model.coef).mapv(f64::abs).sum() < 1e-10);
    assert!(cfg.fit(&x, &array![1, 1, 1, 1, 1]).is_err());
    Ok(())
}

#[test]
fn tied_signed_slopes_keep_the_first_class_and_first_penalty() -> Result<()> {
    let x = array![[-1.], [0.], [-1.], [1.], [2.], [1.], [-1.]];
    let y = array![3, 41, 97, 41, 3, 3, 97];
    let csr = Features::from(&x).to_csr()?;
    for design in [Features::from(&x), Features::from(&csr)] {
        for train in [vec![0, 1, 2, 3, 4], vec![4, 1, 3, 0, 2]] {
            // X'Y = [1, 1, -3], X'X = 7. Test at +1 and -1: the
            // smaller tied label wins the first row for every penalty.
            let split = Split {
                train,
                test: vec![5, 6],
            };
            let cv = RidgeClassifierCV {
                fit_intercept: false,
                ..RidgeClassifierCV::new([1., 2., 0.])
            };
            let fit = cv.fit_with_splits(design, &y, &[split], None)?;
            assert_eq!(fit.scores, array![[1.], [1.], [1.]]);
            assert_eq!(fit.alpha, array![1.]);
            // Both test rows now contribute to the refit.
            let refit = fit.model;
            assert_eq!(refit.model.coef, array![[0.3], [0.1], [-0.5]]);
        }
    }
    Ok(())
}

#[test]
fn weighted_signed_slopes_keep_zero_and_distinguish_a_small_lead() -> Result<()> {
    let x = array![[-2.], [7.], [-1.], [-4.], [-7.], [3.], [5.], [-3.]];
    let w = array![5., 1., 5., 5., 6., 5., 5., 0.];
    let y = array![41, 3, 3, 41, 3, 3, 3, 97];
    let csr = Features::from(&x).to_csr()?;
    let query = array![[1.], [-1.], [0.]];
    let fixed = RidgeClassifier {
        fit_intercept: false,
        ..RidgeClassifier::new(3.)
    };
    let deleted = RidgeClassifierCV {
        fit_intercept: false,
        ..RidgeClassifierCV::new([3.])
    };
    for design in [Features::from(&x), Features::from(&csr)] {
        let fit = fixed.fit_with_sample_weight(design, &y, &w)?;
        let selected = deleted.fit_with_sample_weight(design, &y, &w)?;
        for model in [&fit, &selected.model] {
            // The zero-weight class is still a candidate. The two
            // positive signed sums are both 30 and the denominator 621.
            assert_eq!(model.predict(&query)?, array![3, 41, 3]);
            assert_eq!(model.model.coef.column(0), array![30., -30., 30.] / 621.);
        }
    }
    let x = array![[1.], [1.]];
    let csr = Features::from(&x).to_csr()?;
    let mass = (1_u64 << 51) as f64;
    for design in [Features::from(&x), Features::from(&csr)] {
        for (extra, expected) in [(0., 3), (1., 41)] {
            let weights = array![mass, mass + extra];
            let fit = fixed.fit_with_sample_weight(design, &array![3, 41], &weights)?;
            assert_eq!(fit.predict(&query)?, array![expected, 3, 3]);
            assert_eq!(fit.model.coef[[0, 0]], extra / (2. * mass + extra + 3.));
        }
    }
    Ok(())
}

#[test]
fn signed_slopes_still_require_valid_weights_penalties_and_scales() -> Result<()> {
    let y = array![3, 41];
    for scale in [2_f64.powi(520), 2_f64.powi(-540)] {
        // The slope is finite even when its naive denominator is ∞ or 0.
        let x = array![[-scale], [scale]];
        let csr = Features::from(&x).to_csr()?;
        for design in [Features::from(&x), Features::from(&csr)] {
            let fit = RidgeClassifier {
                fit_intercept: false,
                ..RidgeClassifier::new(0.)
            }
            .fit(design, &y)?;
            assert!((fit.model.coef[[0, 0]] * scale - 1.).abs() < 1e-12);
        }
    }
    for alpha in [-1., f64::NAN, f64::INFINITY] {
        let cfg = RidgeClassifier {
            fit_intercept: false,
            ..RidgeClassifier::new(alpha)
        };
        assert!(cfg.fit(&array![[-1.], [1.]], &y).is_err());
    }
    let cv = RidgeClassifierCV {
        fit_intercept: false,
        ..RidgeClassifierCV::default()
    };
    let split = Split {
        train: vec![0, 1],
        test: vec![2],
    };
    let x = array![[1.], [-1.], [2.]];
    let w = array![0., 0., 1.];
    assert!(
        cv.fit_with_splits(&x, &array![3, 41, 3], &[split], Some(&w))
            .is_err()
    );
    Ok(())
}

#[test]
fn sparse_penalty_never_materializes_the_identity() -> Result<()> {
    let (n, p) = (20_000, 100_000);
    let x = CsrMatrix::new(
        (n, p),
        (0..=n).collect(),
        vec![p - 1; n],
        (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect(),
    )?;
    let y = Vector::from_shape_fn(n, |i| if i % 2 == 0 { 7. } else { 1. });
    let model = Ridge::new(n as f64).fit(&x, &y)?;
    assert!((model.coef[p - 1] - 1.5).abs() < 1e-10);
    assert!((model.intercept - 4.).abs() < 1e-10);
    Ok(())
}

#[test]
fn press_matches_refitting_every_deleted_row_including_zero_weights() -> Result<()> {
    for (n, p) in [(19, 5), (8, 13), (6, 6)] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            if j == 0 || (i + 3 * j) % 4 == 0 {
                0.
            } else {
                ((i * 7 + j * j) as f64).cos()
            }
        });
        let y = Matrix::from_shape_fn((n, 2), |(i, t)| {
            if t == 0 {
                2. * x[[i, 1]] + x[[i, 2]] + 4.
            } else {
                (i as f64).sin()
            }
        });
        let w = Vector::from_shape_fn(n, |i| (i % 5) as f64);
        let csr = Features::from(&x).to_csr()?;
        for fit_intercept in [true, false] {
            let cfg = RidgeCV {
                fit_intercept,
                alpha_per_target: true,
                store_cv_results: true,
                ..RidgeCV::new([0.02, 0.4, 21.])
            };
            let dense = cfg.solve(&x, y.view(), Some(&w))?;
            let sparse = cfg.solve(&csr, y.view(), Some(&w))?;
            assert_eq!(dense.alpha, sparse.alpha);
            assert!((&dense.coef - &sparse.coef).mapv(f64::abs).sum() < 1e-9);
            for (a, &alpha) in cfg.alphas.iter().enumerate() {
                let ridge = Ridge::new(alpha);
                for i in 0..n {
                    let train: Vec<_> = (0..n).filter(|&j| j != i).collect();
                    let model = ridge.solve(
                        &x.select(Axis(0), &train),
                        y.select(Axis(0), &train).view(),
                        Some(&w.select(Axis(0), &train)),
                        fit_intercept,
                    )?;
                    let pred = model.predict(&x.select(Axis(0), &[i]))?;
                    for t in 0..2 {
                        let expected = w[i] * (pred[[0, t]] - y[[i, t]]).powi(2);
                        for model in [&dense, &sparse] {
                            let got = model.cv_results.as_ref().unwrap()[[i, t, a]];
                            assert!(
                                (got - expected).abs() < 1e-8,
                                "row {i} response {t}: {got} vs {expected}"
                            );
                        }
                    }
                }
            }
            for t in 0..2 {
                let expected =
                    Ridge::new(dense.alpha[t]).solve(&x, y.view(), Some(&w), fit_intercept)?;
                assert!(
                    (&dense.coef.row(t) - &expected.coef.row(t))
                        .mapv(f64::abs)
                        .sum()
                        < 1e-9
                );
                assert!((dense.intercept[t] - expected.intercept[t]).abs() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn stratified_folds_keep_class_blocks_and_ties_use_first_penalty() -> Result<()> {
    let y = array![19, 19, 19, 19, 19, 19, 1, 1, 1, 1, 1, 1, 7, 7, 7, 7, 7, 7];
    let x = Matrix::from_shape_fn((y.len(), 3), |(i, j)| f64::from(i / 6 == j));
    let cfg = RidgeClassifierCV {
        cv: Some(3),
        ..RidgeClassifierCV::new([5., 0., 1.])
    };
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.predict(&x)?, y);
    assert_eq!(fit.best_score, array![1.]);
    assert_eq!(fit.alpha, array![5.]);
    assert!(fit.cv_results.is_none());
    let target = Vector::from_elem(18, 7.);
    assert!(RidgeCV::new([0.]).fit(&x, &target).is_err());
    let cv = RidgeCV {
        cv: Some(4),
        ..RidgeCV::new([0., 1.])
    };
    assert_eq!(cv.fit(&x, &target)?.best_score, array![1.]);
    assert!(
        RidgeCV {
            alpha_per_target: true,
            ..cv
        }
        .fit(&x, &target)
        .is_err()
    );
    Ok(())
}
