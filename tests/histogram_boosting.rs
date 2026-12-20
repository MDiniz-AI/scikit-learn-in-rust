use sklearn_rust::{ensemble::*, *};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

fn regressor() -> HistGradientBoostingRegressor {
    HistGradientBoostingRegressor::new()
        .with_max_iter(1)
        .with_min_samples_leaf(1)
        .with_learning_rate(1.)
}

#[test]
fn residual_percentiles_distinguish_interpolation_from_unit_weights() -> Result<()> {
    use HistRegressionLoss::{AbsoluteError, Quantile};
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 1., 2., 4., 6., 8., 10., 1000.];
    let w = Vector::ones(8);
    let cfg = regressor()
        .with_max_leaf_nodes(Some(2))
        .with_min_samples_leaf(2);
    for (weights, loss, baseline, cut, left, right, cost) in [
        (None, AbsoluteError, 5., 4, 1.5, 9., 125.125),
        (Some(&w), AbsoluteError, 4., 3, 1., 8., 125.25),
        (None, Quantile(0.5), 5., 4, 1.5, 9., 62.5625),
        (None, Quantile(0.25), 1.75, 2, 0.25, 4.5, 31.765625),
        (Some(&w), Quantile(0.25), 1., 2, 0., 4., 31.71875),
    ] {
        let fit = cfg.fit_with_loss(&x, &y, weights, loss)?;
        assert_eq!(fit.baseline(), &array![baseline]);
        let expected = Vector::from_shape_fn(8, |i| if i < cut { left } else { right });
        assert_eq!(fit.predict(&x)?, expected);
        close(fit.train_loss[1], cost);
    }
    for q in [0., 1., -0.5, f64::INFINITY, f64::NAN] {
        assert!(cfg.fit_with_loss(&x, &y, None, Quantile(q)).is_err());
    }
    Ok(())
}

#[test]
fn pinball_equal_counts_keep_the_first_split_across_different_bins() -> Result<()> {
    let y = Vector::from_shape_fn(18, |i| i as f64);
    let mut x = Matrix::from_shape_fn((18, 2), |(i, j)| {
        (i >= 14) as u8 as f64 + (j == 0 && i >= 3) as u8 as f64
    });
    x.swap([13, 0], [14, 0]);
    // Both left children take 14 overpredictions, but one adds them
    // as 3 + 11 rows. The two partitions disagree on rows 13 and 14.
    let fit = regressor()
        .with_l2_regularization(1.)
        .with_max_leaf_nodes(Some(2))
        .fit_with_loss(&x, &y, None, HistRegressionLoss::Quantile(0.9))?;
    let pred = fit.predict(&x)?;
    for (i, &value) in pred.iter().enumerate() {
        close(value, if x[[i, 0]] <= 1.5 { 11.7 } else { 16.7 });
    }
    Ok(())
}

#[test]
fn every_finished_leaf_fits_its_own_weighted_residuals() -> Result<()> {
    let x = Matrix::from_shape_fn((257, 5), |(i, j)| ((i * (j + 1) + j) % 29) as f64);
    let w = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64);
    let y = Vector::from_shape_fn(x.nrows(), |i| {
        if w[i] == 0. {
            1e100
        } else {
            x[[i, 0]] * x[[i, 1]] + (i % 17) as f64
        }
    });
    let cfg = regressor()
        .with_max_iter(7)
        .with_learning_rate(0.25)
        .with_l2_regularization(3.)
        .with_max_leaf_nodes(Some(5))
        .with_max_features(0.8);
    let fit = cfg.fit_with_loss(&x, &y, Some(&w), HistRegressionLoss::Quantile(0.75))?;
    assert!(fit.trees().iter().any(|tree| tree.n_leaves() == 5));
    let ids = fit.apply(&x)?;
    let mut before = Vector::from_elem(y.len(), fit.baseline()[0]);
    for (stage, after) in fit.staged_predict(x.clone())?.enumerate() {
        for (id, node) in fit.trees()[stage].nodes().iter().enumerate() {
            let HistNode::Leaf { value, .. } = node else {
                continue;
            };
            // Replicate integer weights for a direct upper-quartile check.
            let mut residuals: Vec<_> = (0..y.len())
                .filter(|&i| ids[[i, stage]] == id)
                .flat_map(|i| std::iter::repeat_n(y[i] - before[i], w[i] as usize))
                .collect();
            residuals.sort_unstable_by(f64::total_cmp);
            let rank = (3 * residuals.len()).div_ceil(4);
            close(*value, residuals[rank - 1] * 0.25);
        }
        let cost: f64 = (0..y.len())
            .map(|i| {
                let r = y[i] - after[i];
                w[i] * (0.75 * r).max(-0.25 * r)
            })
            .sum();
        close(fit.train_loss[stage + 1], cost / w.sum());
        before = after;
    }
    assert_eq!(fit.predict(&x)?, before);
    Ok(())
}

#[test]
fn regularized_gain_and_leaves_use_the_missing_bin() -> Result<()> {
    let x = array![[1.], [2.], [3.], [4.], [f64::NAN], [f64::NAN]];
    let model = regressor()
        .with_max_bins(2)
        .with_min_samples_leaf(2)
        .with_l2_regularization(2.)
        .with_learning_rate(0.75)
        .fit(&x, &array![2., 2., 8., 8., 2., 2.])?;
    assert_eq!(model.bin_thresholds(), &[vec![2.5]]);
    assert_eq!(model.baseline(), &array![4.]);
    let HistNode::Split {
        gain, missing_left, ..
    } = model.trees()[0].nodes()[0]
    else {
        panic!("expected a split");
    };
    assert!(missing_left);
    // G = +/-8, H = 4 or 2; the parent gradient vanishes.
    close(gain, 64. / 6. + 64. / 4.);
    let query = array![[2.5], [2.51], [f64::NAN]];
    assert_eq!(model.predict(&query)?, array![3., 5.5, 3.]);
    assert_eq!(model.apply(&query)?.column(0), array![1, 2, 1]);
    close(model.train_loss[0], 4.);
    close(model.train_loss[1], (4. + 2. * 2.5_f64.powi(2)) / 12.);
    Ok(())
}

#[test]
fn penalty_changes_split_selection_before_shrinking_leaves() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![-8., -1., 4., 5.];
    let cfg = regressor().with_max_leaf_nodes(Some(2));
    // At lambda=0, 64*(1+1/3) > 81*(1/2+1/2). At lambda=2,
    // 64*(1/3+1/5) < 81*(1/4+1/4), so the middle cut wins.
    let plain = cfg.fit(&x, &y)?;
    let penalized = cfg.with_l2_regularization(2.).fit(&x, &y)?;
    assert_eq!(plain.apply(&x)?.column(0), array![1, 2, 2, 2]);
    assert_eq!(penalized.predict(&x)?, array![-2.25, -2.25, 2.25, 2.25]);
    Ok(())
}

#[test]
fn missing_only_splits_learned_right_and_unseen_nan_fallback() -> Result<()> {
    let nan = f64::NAN;
    let x = array![[nan, 7.], [nan, 7.], [nan, nan], [nan, nan]];
    let fit = regressor().fit(&x, &array![1., 1., 9., 9.])?;
    assert_eq!(fit.feature_importances(), &array![0., 1.]);
    assert_eq!(
        fit.predict(&array![[0., f64::MAX], [0., nan]])?,
        array![1., 9.]
    );

    let y = array![0., 0., 0., 4., 4.];
    let seen = regressor().fit(&array![[0.], [0.], [0.], [1.], [nan]], &y)?;
    let unseen = regressor().fit(&array![[0.], [0.], [0.], [1.], [1.]], &y)?;
    close(seen.predict(&array![[nan]])?[0], 4.);
    close(unseen.predict(&array![[nan]])?[0], 0.);
    Ok(())
}

#[test]
fn small_bin_budgets_cut_at_order_statistics_and_average_only_at_jumps() -> Result<()> {
    let x = Matrix::from_shape_fn((8, 1), |(i, _)| i as f64);
    let y = array![0., 0., 0., 3., 3., 3., 9., 9.];
    let cfg = regressor().with_max_bins(3);
    let fit = cfg.fit(&x, &y)?;
    assert_eq!(fit.bin_thresholds(), &[vec![2., 5.]]);
    let q = array![[2.], [2_f64.next_up()], [4.75], [5.], [5_f64.next_up()]];
    assert_eq!(fit.predict(&q)?, array![0., 3., 3., 3., 9.]);
    let jumps = cfg.with_max_bins(4).fit(&x, &y)?;
    assert_eq!(jumps.bin_thresholds(), &[vec![1.5, 3.5, 5.5]]);
    // Both weighted ranks land on the largest observation. Deduplicate
    // the cut, even though no training row is above it.
    let w = array![0., 1., 1., 2., 1., 1., 1., 80.];
    let heavy = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(heavy.bin_thresholds(), &[vec![7.]]);
    assert_eq!(heavy.trees()[0].n_leaves(), 1);
    Ok(())
}

#[test]
fn cap_is_strict_and_draws_with_replacement_from_the_training_partition() -> Result<()> {
    let cfg = regressor()
        .with_random_state(196)
        .with_early_stopping(false)
        .with_max_bins(8);
    for (n, expected) in [
        (200_000, [24_999.5, 99_999.5, 174_999.5]),
        (200_001, [25_065.5, 100_121.5, 174_913.]),
    ] {
        let x = Matrix::from_shape_fn((n, 1), |(i, _)| i as f64);
        let fit = cfg.fit(&x, &Vector::zeros(n))?;
        let cuts = &fit.bin_thresholds()[0];
        assert_eq!([cuts[0], cuts[3], cuts[6]], expected);
        assert_eq!(
            fit.trees()[0].nodes(),
            &[HistNode::Leaf {
                value: 0.,
                count: n
            }]
        );
    }
    Ok(())
}

#[test]
fn zero_rows_affect_leaf_counts_but_not_the_cut_or_newton_step() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.], [1e9]];
    let y = array![0., 0., 0., 8., -1e9];
    let w = array![1., 1., 1., 3., 0.];
    let cfg = regressor().with_max_bins(2).with_l2_regularization(1.);
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.bin_thresholds(), &[vec![2.5]]);
    assert_eq!(fit.predict(&x)?, array![1., 1., 1., 7., 7.]);
    let counted = cfg
        .with_min_samples_leaf(2)
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(counted.trees()[0].n_leaves(), 2);
    assert_eq!(counted.predict(&x)?, fit.predict(&x)?);
    let blocked = cfg
        .with_min_samples_leaf(3)
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(blocked.trees()[0].n_leaves(), 1);
    assert_eq!(blocked.predict(&x)?, Vector::from_elem(5, 4.));
    Ok(())
}

#[test]
fn a_weightless_extreme_target_cannot_poison_the_baseline_or_loss() -> Result<()> {
    let x = array![[77.], [0.], [1.], [f64::NAN]];
    let y = array![-f64::MAX, f64::MAX, f64::MAX, -f64::MAX];
    let fit = regressor().fit_with_sample_weight(&x, &y, &array![0., 1., 1., -0.])?;
    assert_eq!(fit.bin_thresholds(), &[vec![0.5]]);
    assert_eq!(fit.baseline(), &array![f64::MAX]);
    assert_eq!(fit.train_loss, [0., 0.]);
    assert_eq!(fit.trees()[0].n_leaves(), 1);
    Ok(())
}

#[test]
fn zero_weight_class_keeps_its_column_through_stratified_early_stopping() -> Result<()> {
    let x = Matrix::from_shape_fn((12_000, 1), |(i, _)| [0., 1., 100.][i % 3]);
    let y = Labels::from_shape_fn(x.nrows(), |i| [7, 101, 29][i % 3]);
    let w = Vector::from_shape_fn(x.nrows(), |i| f64::from(y[i] != 29));
    let fit = HistGradientBoostingClassifier::new()
        .with_max_iter(6)
        .with_n_iter_no_change(2)
        .with_tol(10.)
        .fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.classes(), &[7, 29, 101]);
    assert_eq!(fit.n_trees_per_iteration(), 3);
    assert_eq!(fit.bin_thresholds(), &[vec![0.5]]);
    assert!(fit.stopped_early);
    assert_eq!(fit.n_iter(), 2);
    assert_eq!(fit.validation_loss.as_ref().unwrap().len(), 3);
    let q = array![[0.], [1.], [f64::NAN]];
    assert_eq!(fit.predict(&q)?, array![7, 101, 101]);
    for stage in fit.staged_predict_proba(q.clone())? {
        assert_eq!(stage.dim(), (3, 3));
        for row in stage.rows() {
            close(row.sum(), 1.);
            assert!(0. < row[1] && row[1] < 1e-15);
        }
    }
    Ok(())
}

#[test]
fn one_label_retains_a_negative_margin_and_two_probability_columns() -> Result<()> {
    let x = array![[1.], [2.], [f64::NAN], [4.]];
    let y = Labels::from_elem(4, 71);
    let cfg = HistGradientBoostingClassifier::new().with_max_iter(2);
    let model = cfg.fit(&x, &y)?;
    assert_eq!(model.classes(), &[71]);
    assert_eq!(model.predict(&x)?, y);
    assert_eq!(model.n_trees_per_iteration(), 1);
    assert!(model.decision_function(&x)?.iter().all(|&z| z < 0.));
    let p = model.predict_proba(&x)?;
    assert_eq!(p.dim(), (4, 2));
    close(p[[0, 1]] / f64::EPSILON, 10.);
    for stage in model.staged_predict_proba(x.clone())? {
        assert_eq!(stage, p);
    }
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(4))
            .is_err()
    );
    Ok(())
}

#[test]
fn zero_mass_binary_prior_is_clipped_and_holdout_needs_two_contributing_sets() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.]];
    let y = array![9, 9, 2, 2];
    let cfg = HistGradientBoostingClassifier::new().with_max_iter(1);
    let w = array![0., 0., 1., 0.];
    let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert_eq!(fit.classes(), &[2, 9]);
    assert_eq!(fit.n_trees_per_iteration(), 1);
    let p = fit.predict_proba(&x)?;
    close(p[[0, 1]] / f64::EPSILON, 10.);
    assert!(
        cfg.with_early_stopping(true)
            .with_validation_fraction(Some(0.5))
            .fit_with_sample_weight(&x, &y, &w)
            .is_err()
    );
    assert!(
        cfg.fit_with_sample_weight(&x, &y, &Vector::zeros(4))
            .is_err()
    );
    Ok(())
}

#[test]
fn indicator_blocks_keep_light_children_zero_mass_rows_and_first_ties() -> Result<()> {
    // The final two rows meet the count limit, but only one has curvature.
    // Subtracting the larger child's curvature from the parent loses it.
    for n in [255, 256, 513] {
        for width in 4..=7 {
            let x = Matrix::from_shape_fn((n, width), |(i, j)| {
                if j == 3 || j == width - 1 {
                    f64::from(i >= n - 2)
                } else {
                    f64::from(i % (j + 2) == 0)
                }
            });
            let mut y = Vector::zeros(n);
            y[n - 1] = 9.;
            let mut w = Vector::from_elem(n, 1e18);
            w[n - 2] = 0.;
            w[n - 1] = 1.;
            let fit = regressor()
                .with_min_samples_leaf(2)
                .with_max_leaf_nodes(Some(2))
                .fit_with_sample_weight(&x, &y, &w)?;
            assert!(matches!(
                fit.trees()[0].nodes(),
                [
                    HistNode::Split {
                        feature: 3,
                        missing_left: true,
                        ..
                    },
                    HistNode::Leaf { .. },
                    HistNode::Leaf { count: 2, .. }
                ]
            ));
            close(fit.predict(&x)?[n - 2], 9.);
        }
    }
    Ok(())
}

#[test]
fn a_two_bin_column_with_missing_values_needs_a_separate_count() -> Result<()> {
    for width in 1..=7 {
        let x = Matrix::from_shape_fn((300, width), |(i, j)| {
            if j == width - 1 && i >= 297 {
                f64::NAN
            } else {
                (i % 2) as f64
            }
        });
        let y = Vector::from_shape_fn(300, |i| if i >= 297 { 10. } else { 0. });
        let fit = regressor()
            .with_min_samples_leaf(3)
            .with_max_leaf_nodes(Some(2))
            .fit(&x, &y)?;
        assert!(matches!(
            fit.trees()[0].nodes()[0],
            HistNode::Split { feature, threshold, missing_left: false, .. }
                if feature == width - 1 && threshold == f64::INFINITY
        ));
        close(fit.predict(&x)?[299], 10.);
    }
    Ok(())
}

#[test]
fn blocked_scans_keep_feature_order_and_rare_curvature() -> Result<()> {
    // The best column and its duplicate are in different blocks. The last
    // row has enough curvature for a leaf, but adding it to 1e18 erases it.
    let x = Matrix::from_shape_fn((32, 9), |(i, j)| match j {
        3 | 8 => {
            if i == 31 {
                f64::NAN
            } else {
                0.
            }
        }
        4 => f64::NAN,
        _ => (i % (j + 1)) as f64,
    });
    let y = Vector::from_shape_fn(32, |i| if i == 31 { 9. } else { 0. });
    let weights = Vector::from_shape_fn(32, |i| if i == 31 { 1. } else { 1e18 });
    let fit = regressor().fit_with_sample_weight(&x, &y, &weights)?;
    assert!(matches!(
        fit.trees()[0].nodes()[0],
        HistNode::Split { feature: 3, .. }
    ));
    close(fit.predict(&x)?[31], 9.);
    // With the tied feature removed, only the scalar tail can isolate NaN.
    let mut tail = x.clone();
    tail.column_mut(3).fill(0.);
    let tail_fit = regressor().fit_with_sample_weight(&tail, &y, &weights)?;
    assert!(matches!(
        tail_fit.trees()[0].nodes()[0],
        HistNode::Split { feature: 8, .. }
    ));
    assert_eq!(fit.predict(&x)?, tail_fit.predict(&tail)?);
    Ok(())
}

#[test]
fn best_first_growth_spends_the_last_leaf_on_the_larger_gain() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![0., 2., 10., 16.];
    let cfg = regressor().with_max_leaf_nodes(Some(3));
    let fit = cfg.fit(&x, &y)?;
    // After splitting at 1.5, splitting the right pair gains 18 versus 2.
    assert_eq!(fit.trees()[0].depth(), 2);
    assert_eq!(fit.predict(&x)?, array![1., 1., 10., 16.]);
    let stump = cfg.with_max_depth(Some(1)).fit(&x, &y)?;
    assert_eq!(stump.predict(&x)?, array![1., 1., 13., 13.]);
    Ok(())
}

#[test]
fn binary_and_multiclass_use_pre_stage_diagonal_curvature() -> Result<()> {
    let x = array![[0.], [0.], [1.], [1.], [2.], [2.]];
    let cfg = HistGradientBoostingClassifier::new()
        .with_max_iter(1)
        .with_min_samples_leaf(2)
        .with_learning_rate(0.5);
    let binary = cfg
        .with_l2_regularization(2. / 3.)
        .fit(&x, &array![9, 9, 2, 2, 2, 2])?;
    assert_eq!(binary.classes(), &[2, 9]);
    assert_eq!(binary.n_trees_per_iteration(), 1);
    let logits = binary.decision_function(&x)?;
    // p = 1/3. On the positive side G = -4/3 and H = 4/9.
    close(logits[[0, 0]], 0.5_f64.ln() + 0.6);
    close(logits[[2, 0]], 0.5_f64.ln() - 3. / 7.);
    close(
        binary.predict_proba(&x)?[[0, 1]],
        1. / (1. + (-logits[[0, 0]]).exp()),
    );

    let y = array![11, 11, 22, 22, 33, 33];
    let multi = cfg.fit(&x, &y)?;
    assert_eq!(multi.n_trees_per_iteration(), 3);
    for ((i, j), &v) in multi.decision_function(&x)?.indexed_iter() {
        close(v, if i / 2 == j { 1.5 } else { -0.75 });
    }
    let prob = multi.predict_proba(&x)?;
    for row in prob.rows() {
        close(row.sum(), 1.);
    }
    assert_eq!(multi.predict(&x)?, y);
    assert_eq!(multi.staged_predict_proba(x)?.last().unwrap(), prob);
    close(multi.train_loss[1], -prob[[0, 0]].ln());
    Ok(())
}

#[test]
fn the_same_numeric_cut_can_send_missing_queries_both_ways() -> Result<()> {
    // Feature 0 separates the groups. Both then cut feature 1 at 0.5,
    // but the larger child is on the left in only the first group.
    let x = array![[0., 0.], [0., 0.], [0., 1.], [1., 0.], [1., 1.], [1., 1.]];
    let fit = regressor()
        .with_max_iter(8)
        .fit(&x, &array![0., 0., 3., 12., 15., 15.])?;
    let q = Matrix::from_shape_fn(
        (257, 2),
        |(i, j)| {
            if j == 0 { (i % 2) as f64 } else { f64::NAN }
        },
    );
    assert_eq!(
        fit.predict(&q)?,
        Vector::from_shape_fn(q.nrows(), |i| if i % 2 == 0 { 0. } else { 15. })
    );
    Ok(())
}

#[test]
fn packed_and_strided_queries_agree_at_every_stage_and_across_tile_edges() -> Result<()> {
    let x = Matrix::from_shape_fn((63, 2), |(i, j)| {
        if i % 13 == j {
            f64::NAN
        } else {
            ((i / (1 + j * 6)) % 7) as f64
        }
    });
    let y = Labels::from_shape_fn(x.nrows(), |i| (i % 7 + i / 7) % 3);
    // 69 trees put a block boundary partway through a three-class stage.
    let fit = HistGradientBoostingClassifier::new()
        .with_max_iter(23)
        .with_min_samples_leaf(2)
        .fit(&x, &y)?;
    // Include exact cut ties, unseen extremes, missing features and a tail.
    let strided = Matrix::from_shape_fn((515, 5), |(i, j)| match (i + 3 * j) % 17 {
        0 => f64::NAN,
        1 => f64::NEG_INFINITY,
        2 => f64::INFINITY,
        k => (k - 3) as f64 * 0.5,
    })
    .slice_move(ndarray::s![..;-1, 1..;2]);
    let packed = strided.as_standard_layout().into_owned();
    let expected = fit.decision_function(&strided)?;
    assert_eq!(fit.decision_function(&packed)?, expected);
    assert_eq!(fit.apply(&packed)?, fit.apply(&strided)?);
    let stages: Vec<_> = fit.staged_raw_predict(packed)?.collect();
    assert_eq!(stages.len(), 23);
    assert_eq!(stages.last(), Some(&expected));
    assert_eq!(stages, fit.staged_raw_predict(strided)?.collect::<Vec<_>>());
    Ok(())
}

#[test]
fn training_loss_matches_rerouting_each_weighted_multiclass_stage() -> Result<()> {
    let x = Matrix::from_shape_fn((257, 9), |(i, j)| match (i * (2 * j + 1) + j) % 37 {
        0 => f64::NAN,
        1 => f64::INFINITY,
        k => k as f64,
    });
    let y = Labels::from_shape_fn(x.nrows(), |i| (i / 7 + i % 2) % 3);
    let w = Vector::from_shape_fn(x.nrows(), |i| (i % 5) as f64);
    // A capped tree can have both terminal leaves and leaves with pending
    // splits. Without a leaf cap the depth limit ends growth instead.
    for leaves in [Some(2), Some(6), None] {
        let fit = HistGradientBoostingClassifier::new()
            .with_max_iter(7)
            .with_max_leaf_nodes(leaves)
            .with_max_depth(Some(4))
            .with_min_samples_leaf(3)
            .with_max_features(0.75)
            .with_max_bins(16)
            .fit_with_sample_weight(&x, &y, &w)?;
        if let Some(limit) = leaves {
            assert!(fit.trees().iter().any(|t| t.n_leaves() == limit));
        }
        for (stage, p) in fit.staged_predict_proba(x.clone())?.enumerate() {
            let loss: f64 = (0..y.len()).map(|i| -w[i] * p[[i, y[i]]].ln()).sum();
            close(fit.train_loss[stage + 1], loss / w.sum());
        }
    }
    Ok(())
}

#[test]
fn stopping_counts_from_baseline_and_keeps_the_last_stage() -> Result<()> {
    let x = array![[0.], [1.], [2.], [3.]];
    let y = array![0., 0., 2., 2.];
    let fit = regressor()
        .with_max_iter(10)
        .with_early_stopping(true)
        .with_validation_fraction(None)
        .with_n_iter_no_change(2)
        .with_tol(0.)
        .fit(&x, &y)?;
    assert!(fit.stopped_early);
    assert_eq!(fit.n_iter(), 3);
    assert_eq!(fit.train_loss, [0.5, 0., 0., 0.]);
    assert!(fit.validation_loss.is_none());
    assert_eq!(
        fit.staged_predict(x.clone())?.last().unwrap(),
        fit.predict(&x)?
    );
    Ok(())
}

#[test]
fn validation_can_stop_while_training_loss_is_falling() -> Result<()> {
    // Whichever row is held out, both nearest neighbors (or the only
    // neighbor at an endpoint) have the opposite sign.
    let x = array![[0.], [1.], [2.], [3.]];
    let fit = regressor()
        .with_max_iter(8)
        .with_learning_rate(0.5)
        .with_early_stopping(true)
        .with_validation_fraction(Some(0.25))
        .with_n_iter_no_change(1)
        .fit(&x, &array![-1., 1., -1., 1.])?;
    assert_eq!(fit.n_iter(), 1);
    close(fit.train_loss[0], 4. / 9.);
    close(fit.train_loss[1], 1. / 9.);
    let held = fit.validation_loss.as_ref().unwrap();
    close(held[0], 8. / 9.);
    close(held[1], 25. / 18.);
    Ok(())
}

#[test]
fn a_lone_signal_reveals_the_seeded_subset_at_the_root() -> Result<()> {
    // Each fit can split only if its one informative feature is drawn.
    // Seven columns at half the width means four candidates, not three.
    let y = array![-1., -1., 1., 1.];
    let cfg = regressor()
        .with_max_leaf_nodes(Some(2))
        .with_max_features(0.5)
        .with_random_state(42);
    for (width, selected) in [(7, &[2, 4, 5, 6][..]), (6, &[2, 4, 5][..])] {
        let mut found = Vec::new();
        for j in 0..width {
            let mut x = Matrix::zeros((4, width));
            x.column_mut(j).assign(&y);
            let mut q = Matrix::zeros((1, width));
            q[[0, j]] = 0.5;
            match cfg.fit(&x, &y)?.predict(&q)?[0] {
                1. => found.push(j),
                0. => {}
                other => panic!("unexpected prediction: {other}"),
            }
        }
        assert_eq!(found, selected);
    }
    Ok(())
}

#[test]
fn external_draws_replay_a_weighted_fit_and_can_change_only_the_feature_sample() -> Result<()> {
    let x = Matrix::from_shape_fn((64, 7), |(i, j)| if j == 2 { i as f64 } else { 0. });
    let y = Vector::from_shape_fn(64, |i| if i < 32 { -1. } else { 1. });
    let w = Vector::from_shape_fn(64, |i| (i % 3 + 1) as f64);
    let cfg = regressor()
        .with_early_stopping(true)
        .with_validation_fraction(Some(0.25))
        .with_max_features(0.5);
    let seeds = HistBoostingSeeds {
        split: 1_608_637_542,
        features: 3_421_126_067,
    };
    let expected = cfg
        .with_random_state(42)
        .fit_with_sample_weight(&x, &y, &w)?;
    let replay = cfg.fit_with_seeds(&x, &y, Some(&w), seeds)?;
    assert_eq!(expected.validation_loss, replay.validation_loss);
    assert_eq!(expected.predict(&x)?, replay.predict(&x)?);
    let other = cfg.fit_with_seeds(
        &x,
        &y,
        Some(&w),
        HistBoostingSeeds {
            features: 0,
            ..seeds
        },
    )?;
    assert_eq!(replay.bin_thresholds(), other.bin_thresholds());
    assert_eq!(replay.baseline(), other.baseline());
    assert_ne!(replay.predict(&x)?, other.predict(&x)?);
    Ok(())
}

#[test]
fn seeded_stratified_holdout_is_excluded_from_binning_and_fitting() -> Result<()> {
    let x = Matrix::from_shape_fn(
        (40, 2),
        |(i, j)| if j == 0 { i as f64 } else { (i % 2) as f64 },
    );
    let y = Labels::from_shape_fn(40, |i| i % 2);
    let cfg = HistGradientBoostingClassifier::new()
        .with_max_iter(8)
        .with_min_samples_leaf(2)
        .with_max_features(0.5)
        .with_random_state(77)
        .with_early_stopping(true)
        .with_validation_fraction(Some(0.25))
        .with_tol(10.)
        .with_n_iter_no_change(3);
    let a = cfg.fit(&x, &y)?;
    let b = cfg.fit(&x, &y)?;
    assert_eq!(a.bin_thresholds()[0].len(), 29);
    assert_eq!(a.bin_thresholds(), b.bin_thresholds());
    assert_ne!(
        a.bin_thresholds(),
        cfg.with_random_state(78).fit(&x, &y)?.bin_thresholds()
    );
    assert_eq!(a.validation_loss, b.validation_loss);
    assert_eq!(a.predict_proba(&x)?, b.predict_proba(&x)?);
    assert_eq!(a.n_iter(), 3);
    assert_eq!(a.validation_loss.as_ref().unwrap().len(), 4);
    close(a.baseline()[0], 0.);
    close(a.validation_loss.as_ref().unwrap()[0], 2_f64.ln());
    Ok(())
}

#[test]
fn adjacent_floats_and_the_last_byte_bin_stay_distinct_from_nan() -> Result<()> {
    let lo = 1_f64.next_up();
    let x = array![[lo], [lo.next_up()]];
    let y = array![0., 2.];
    assert_eq!(regressor().fit(&x, &y)?.predict(&x)?, y);
    let x = Matrix::from_shape_fn(
        (256, 1),
        |(i, _)| if i == 255 { f64::NAN } else { i as f64 },
    );
    let y = Vector::from_shape_fn(256, |i| if i == 254 { 256. } else { 0. });
    let fit = regressor().fit(&x, &y)?;
    assert_eq!(fit.bin_thresholds()[0].len(), 254);
    assert_eq!(fit.predict(&x)?, y);
    Ok(())
}

#[test]
fn infinite_observations_are_ordered_and_do_not_share_the_missing_bin() -> Result<()> {
    let inf = f64::INFINITY;
    let x = array![[-inf], [0.], [inf], [f64::NAN]];
    let y = array![0., 2., 4., 6.];
    let q = array![
        [-inf],
        [-f64::MAX],
        [1e300],
        [1e300_f64.next_up()],
        [inf],
        [f64::NAN]
    ];
    let fit = regressor().fit(&x, &y)?;
    assert_eq!(fit.bin_thresholds(), &[vec![-inf, 1e300]]);
    assert_eq!(fit.predict(&q)?, array![0., 2., 2., 4., 4., 6.]);
    assert_eq!(
        fit.staged_predict(q.clone())?.next().unwrap(),
        fit.predict(&q)?
    );
    assert_ne!(fit.apply(&q)?[[4, 0]], fit.apply(&q)?[[5, 0]]);
    let pair = array![[-inf], [inf]];
    let unsplit = regressor().fit(&pair, &array![0., 2.])?;
    assert!(unsplit.bin_thresholds()[0].is_empty());
    assert_eq!(unsplit.predict(&pair)?, array![1., 1.]);
    Ok(())
}

#[test]
fn reject_invalid_shapes_nonfinite_targets_overflow_and_invalid_limits() -> Result<()> {
    let x = array![[0.], [1.]];
    let y = array![0., 4.];
    let cfg = regressor();
    for invalid in [
        cfg.with_max_bins(1),
        cfg.with_max_bins(256),
        cfg.with_max_iter(0),
        cfg.with_learning_rate(f64::NAN),
        cfg.with_learning_rate(f64::MAX),
        cfg.with_l2_regularization(-1.),
        cfg.with_max_depth(Some(0)),
        cfg.with_max_leaf_nodes(Some(1)),
        cfg.with_min_samples_leaf(0),
        cfg.with_max_features(f64::NAN),
        cfg.with_tol(f64::INFINITY),
        cfg.with_validation_fraction(Some(1.)),
        cfg.with_n_iter_no_change(0),
        cfg.with_random_state(1 << 32),
    ] {
        assert!(invalid.fit(&x, &y).is_err(), "{invalid:?}");
    }
    assert!(cfg.fit(&Matrix::zeros((2, 0)), &y).is_err());
    assert!(cfg.fit(&x, &array![1.]).is_err());
    assert!(cfg.fit(&x, &array![1., f64::NAN]).is_err());
    assert!(cfg.fit(&x, &array![f64::MAX, -f64::MAX]).is_err());
    for w in [array![0., 0.], array![1., -1.], array![1., f64::INFINITY]] {
        assert!(cfg.fit_with_sample_weight(&x, &y, &w).is_err());
    }
    let fit = cfg.with_random_state(u32::MAX.into()).fit(&x, &y)?;
    assert!(fit.predict(&array![[1., 2.]]).is_err());
    for v in [f64::INFINITY, f64::NEG_INFINITY] {
        assert!(cfg.fit(&x, &array![0., v]).is_err());
    }
    let cls = HistGradientBoostingClassifier::new();
    assert!(cls.fit(&Matrix::zeros((0, 1)), &Labels::zeros(0)).is_err());
    assert!(
        cls.with_early_stopping(true)
            .fit(&x, &array![1, 2])
            .is_err()
    );
    Ok(())
}
