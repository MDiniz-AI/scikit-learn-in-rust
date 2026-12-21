use sklearn_rust::linear_model::LogisticRegression;
use sklearn_rust::{linear_model::Perceptron, naive_bayes::GaussianNB, *};

#[test]
fn logistic_stable_tails_and_sparse_class_ids() -> Result<()> {
    let x = array![[-2.], [-1.], [1.], [2.]];
    let fit = LogisticRegression::new()
        .with_tol(1e-10)
        .fit(&x, &array![91, 91, 4, 4])?;
    assert!(fit.converged);
    assert_eq!(fit.classes(), &[4, 91]);
    assert!((fit.weight_matrix()[[0, 0]] + 1.00659431).abs() < 1e-7);
    let query = array![[-1e4], [0.], [1e4]];
    assert!(fit.predict_log_proba(&query)?.iter().all(|v| v.is_finite()));
    assert_eq!(fit.predict(&query)?, array![91, 4, 4]);
    Ok(())
}

#[test]
fn binary_scores_preserve_small_tails_and_match_sparse_and_strided_inputs() -> Result<()> {
    let x = array![[-2., 0.], [-1., 1.], [1., -1.], [2., 0.], [1e100, 0.]];
    let y = array![4, 4, 91, 91, 4];
    let weights = array![1., 2., 1., 3., 0.];
    let csr = csr::Features::from(&x).to_csr()?;
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    for intercept in [false, true] {
        let cfg = LogisticRegression::new()
            .with_fit_intercept(intercept)
            .with_tol(1e-10);
        let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
        let sparse = cfg.fit_with_sample_weight(&csr, &y, &weights)?;
        assert_eq!(fit.weight_matrix(), sparse.weight_matrix());
        assert_eq!(fit.intercept_vec(), sparse.intercept_vec());
        assert_eq!(fit.predict_proba(&x)?, sparse.predict_proba(&csr)?);
        assert_eq!(fit.predict_log_proba(&x)?, fit.predict_log_proba(&strided)?);
        let q = array![[-60., 0.], [60., 0.]];
        let p = fit.predict_proba(&q)?;
        let logp = fit.predict_log_proba(&q)?;
        for (i, j) in [(0, 1), (1, 0)] {
            assert!(p[[i, j]] > 0. && p[[i, j]] < 1e-18);
            assert!((p[[i, j]].ln() - logp[[i, j]]).abs() < 1e-12);
            assert!(logp[[i, 1 - j]] < 0.);
        }
        assert!(fit.predict_proba(&array![[f64::INFINITY, 0.]]).is_err());
        assert!(fit.predict_log_proba(&array![[1.]]).is_err());
    }
    Ok(())
}

#[test]
fn binary_batches_match_strided_training_and_scalar_margins() -> Result<()> {
    let mut x = Matrix::from_shape_fn((63, 57), |(i, j)| {
        ((i + 3) as f64 * (j + 1) as f64 * 0.071).sin()
    });
    let y = Labels::from_shape_fn(x.nrows(), |i| if x[[i, 5]] > 0.1 { 91 } else { 4 });
    let w = Vector::from_shape_fn(x.nrows(), |i| (i % 7) as f64 / 3.);
    x.row_mut(7).fill(f64::MAX); // Ignored even if its dot product overflows.
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    for intercept in [false, true] {
        let cfg = LogisticRegression::new().with_fit_intercept(intercept);
        let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
        let reference = cfg.fit_with_sample_weight(&strided, &y, &w)?;
        assert_eq!(fit.weight_matrix(), reference.weight_matrix());
        assert_eq!(fit.intercept_vec(), reference.intercept_vec());
        assert_eq!(fit.loss, reference.loss);
        assert_eq!(fit.n_iter, reference.n_iter);
        assert_eq!(fit.gradient_norm, reference.gradient_norm);
        for n in [1, 3, 4, 5, 6, 7, 512, 1027] {
            let q = Matrix::from_shape_fn((n, x.ncols()), |(i, j)| ((i + 5 * j) as f64).cos());
            let expected = Matrix::from_shape_fn((n, 1), |(i, _)| {
                (0..q.ncols()).fold(fit.intercept_vec()[0], |z, j| {
                    z + q[[i, j]] * fit.weight_matrix()[[0, j]]
                })
            });
            assert_eq!(fit.decision_function(&q)?, expected);
            let sparse = csr::Features::from(&q).to_csr()?;
            assert_eq!(fit.predict_proba(&q)?, reference.predict_proba(&sparse)?);
            assert_eq!(
                fit.predict_log_proba(&q)?,
                reference.predict_log_proba(&sparse)?
            );
            assert_eq!(fit.predict(&q)?, reference.predict(&sparse)?);
        }
        let mut q = Matrix::zeros((5, x.ncols()));
        let extreme = fit.weight_matrix().row(0).mapv(|v| f64::MAX.copysign(v));
        q.row_mut(1).assign(&extreme);
        assert!(fit.predict_proba(&q).is_err());
        q.row_mut(1).fill(0.);
        q.row_mut(4).assign(&extreme);
        assert!(fit.decision_function(&q).is_err());
    }
    Ok(())
}

#[test]
fn binary_gradient_carries_the_running_sum_across_batches() -> Result<()> {
    // At zero, the first four samples contribute 1. The next four add
    // 2^54, -2^54, 0, 0. Summing that second group first would retain 1.
    let mut x = Matrix::zeros((9, 24));
    x[[3, 23]] = 2.;
    x[[4, 23]] = 2_f64.powi(55);
    x[[5, 23]] = x[[4, 23]];
    x[[8, 23]] = 0.5;
    let y = array![0, 1, 0, 0, 0, 1, 0, 1, 0];
    let fit = LogisticRegression::new()
        .with_fit_intercept(false)
        .with_tol(0.1)
        .fit(&x, &y)?;
    assert_eq!(fit.n_iter, 0);
    assert_eq!(fit.gradient_norm, 0.25 / 9.);
    Ok(())
}

#[test]
fn weighted_binary_shards_merge_reproducibly_across_worker_counts() -> Result<()> {
    for width in [5, 29] {
        check_binary_shards(width)?;
    }
    Ok(())
}

fn check_binary_shards(width: usize) -> Result<()> {
    let x = Matrix::from_shape_fn((6321, width), |(i, j)| {
        if j < 5 {
            ((i * (j + 2) + j) % 29) as f64 / 10. - 1.
        } else {
            ((i + 1) as f64 * (j + 1) as f64 * 0.071).sin()
        }
    });
    let y = Labels::from_shape_fn(x.nrows(), |i| {
        usize::from(x[[i, 0]] + (i as f64).sin() > 0.5)
    });
    let weights = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64);
    let cfg = LogisticRegression::new().with_tol(1e-9);
    let train = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| cfg.fit_with_sample_weight(&x, &y, &weights))
    };
    let serial = train(1)?;
    let parallel = train(4)?;
    assert!(serial.converged);
    assert_eq!(serial.weight_matrix(), parallel.weight_matrix());
    assert_eq!(serial.intercept_vec(), parallel.intercept_vec());
    assert_eq!(serial.loss, parallel.loss);
    let csr = csr::Features::from(&x).to_csr()?;
    let sparse = cfg.fit_with_sample_weight(&csr, &y, &weights)?;
    assert!((serial.loss - sparse.loss).abs() < 1e-10);
    assert!(
        (serial.weight_matrix() - sparse.weight_matrix())
            .mapv(f64::abs)
            .sum()
            < 1e-7
    );
    Ok(())
}

#[test]
fn softmax_sparse_and_dense_have_the_same_solution() -> Result<()> {
    let x = array![
        [3., 0.],
        [4., 0.],
        [0., 3.],
        [0., 4.],
        [-2., -2.],
        [-3., -3.]
    ];
    let y = array![10, 10, 41, 41, 7, 7];
    let csr = csr::Features::from(&x).to_csr()?;
    let cfg = LogisticRegression::new().with_tol(1e-8);
    let fit = cfg.fit(&csr, &y)?;
    assert!(fit.converged);
    assert_eq!(fit.predict(&x)?, y);
    let p = fit.predict_proba(&csr)?;
    assert!((p.sum_axis(Axis(1)) - 1.).mapv(f64::abs).sum() < 1e-12);
    assert!(
        (p - cfg.fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-10
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(6))
            .is_err()
    );
    Ok(())
}

#[test]
fn logistic_restarts_use_class_rows_and_recompute_the_objective() -> Result<()> {
    let x = array![
        [1., 0.],
        [2., 1.],
        [0., 3.],
        [0., 4.],
        [-2., -2.],
        [-3., -3.]
    ];
    let csr = csr::Features::from(&x).to_csr()?;
    let w = array![1., 2., 0., 1., 1., 3.];
    let cfg = LogisticRegression::new().with_tol(1e-8).with_max_iter(500);
    for y in [array![10, 10, 41, 41, 7, 7], array![7, 7, 41, 41, 7, 7]] {
        let fit = cfg.fit_elastic(&x, &y, Some(&w), 0.25)?;
        assert!(fit.converged && fit.n_iter > 0);
        let start = Some((fit.weight_matrix(), fit.intercept_vec()));
        let same = cfg.fit_from(&csr, &y, Some(&w), 0.25, start)?;
        assert_eq!(same.n_iter, 0);
        assert!(same.converged);
        assert_eq!(same.loss, fit.loss);
        assert_eq!(same.gradient_norm, fit.gradient_norm);
        assert_eq!(same.predict_proba(&x)?, fit.predict_proba(&x)?);
        let changed = cfg.with_alpha(2.).with_fit_intercept(false);
        let warm = changed.fit_from(&x, &y, None, 0., start)?;
        let cold = changed.fit(&x, &y)?;
        assert!(warm.converged && warm.n_iter > 0);
        assert!(warm.intercept_vec().iter().all(|&v| v == 0.));
        assert!((warm.loss - cold.loss).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn weighted_softmax_matches_strided_fits_and_ordered_scores_across_batches() -> Result<()> {
    // Nonconsecutive labels, a bias option and a zero-weight extreme row.
    let mut x = Matrix::from_shape_fn((19, 27), |(i, j)| ((i * 17 + j * 7) as f64).sin());
    x.row_mut(0).fill(1e300);
    let strided = x.t().as_standard_layout().into_owned().reversed_axes();
    let weights = Vector::from_shape_fn(19, |i| (i % 5) as f64 / 3.);
    // Exercise the eight-query fallback and every four-query packed tail.
    let q = Matrix::from_shape_fn((67, x.ncols()), |(i, j)| ((i * 3 + j * 13) as f64).cos());
    for classes in 3..=9 {
        let y = Labels::from_shape_fn(19, |i| 41 + 7 * (i % classes));
        for intercept in [false, true] {
            let cfg = LogisticRegression::new().with_fit_intercept(intercept);
            let fit = cfg.fit_with_sample_weight(&x, &y, &weights)?;
            let control = cfg.fit_with_sample_weight(&strided, &y, &weights)?;
            assert_eq!(fit.weight_matrix(), control.weight_matrix());
            assert_eq!(fit.intercept_vec(), control.intercept_vec());
            assert_eq!(fit.loss, control.loss);
            assert_eq!(fit.n_iter, control.n_iter);
            let expected = Matrix::from_shape_fn((q.nrows(), classes), |(i, k)| {
                (0..q.ncols()).fold(fit.intercept_vec()[k], |z, j| {
                    z + q[[i, j]] * fit.weight_matrix()[[k, j]]
                })
            });
            for n in [19, 63, 64, 65, 66, 67] {
                let batch = q.slice(ndarray::s![..n, ..]).to_owned();
                let sparse = csr::Features::from(&batch).to_csr()?;
                assert_eq!(
                    fit.decision_function(&batch)?,
                    expected.slice(ndarray::s![..n, ..])
                );
                assert_eq!(fit.predict_proba(&batch)?, fit.predict_proba(&sparse)?);
            }
            assert!(fit.decision_function(&Matrix::zeros((8, 12))).is_err());
        }
    }
    Ok(())
}

#[test]
fn dense_logistic_rejects_nonfinite_features_even_at_zero_slopes() -> Result<()> {
    for classes in [2, 3, 7, 9] {
        let x = Matrix::from_shape_fn((90, 24), |(i, j)| f64::from(i % classes == j));
        let y = Labels::from_shape_fn(90, |i| i % classes);
        let model = LogisticRegression::new().fit(&x, &y)?;
        assert!(model.weight_matrix().column(23).iter().all(|&w| w == 0.));
        for (n, invalid) in [(7, f64::NAN), (8, f64::INFINITY), (65, f64::NEG_INFINITY)] {
            let mut q = Matrix::zeros((n, 24));
            q[[n - 1, 23]] = invalid;
            let message = model.predict_proba(&q).unwrap_err();
            assert!(message.contains("NaN"), "{message}");
            assert_eq!(model.decision_function(&q).unwrap_err(), message);
        }
        let mut q = Matrix::zeros((65, 24));
        q[[64, 0]] = f64::MAX;
        assert!(model.predict(&q).unwrap_err().contains("overflow"));
        assert!(model.predict(&Matrix::zeros((0, 24))).is_err());
    }
    Ok(())
}

#[test]
fn late_classes_keep_original_label_ids() -> Result<()> {
    let x = array![[-3.], [-2.], [-1.], [1.], [2.], [3.]];
    let y = array![42, 42, 42, 7, 7, 7];
    let mut m = GaussianNB::fit(&array![[-3.], [-2.]], &array![42, 42])?;
    m.partial_fit(&array![[-1.], [1.], [2.], [3.]], &array![42, 7, 7, 7])?;
    let probs = m.predict_proba(&x)?;
    assert_eq!(m.classes(), vec![7, 42]);
    assert_eq!(m.predict(&x)?, y);
    assert!(
        (probs - GaussianNB::fit(&x, &y)?.predict_proba(&x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-12
    );
    let test = array![[-2.5], [1.5]];
    assert_eq!(
        Perceptron { max_iter: 20 }.fit(&x, &y)?.predict(&test)?,
        array![42, 7]
    );
    Ok(())
}
