use sklearn_rust::{csr::Features, naive_bayes::*, *};

#[test]
fn fractional_presence_is_not_an_integer_cache_key() -> Result<()> {
    // Each class has unit mass, but the first word occurs in 1/4 vs 3/4
    // of that mass. Smoothing gives 3/8 vs 5/8. Extra words are always absent.
    let y = array![7, 7, 41, 41];
    let w = array![0.25, 0.75, 0.75, 0.25];
    let cfg = BernoulliNB {
        binarize: Some(1.),
        ..BernoulliNB::new(0.5)
    };
    for width in [1, 511, 512, 16384] {
        let mut x = Matrix::zeros((4, width));
        x.column_mut(0).assign(&array![2., 1., 2., 0.]);
        let csr = Features::from(&x).to_csr()?;
        let fit = cfg.fit_with_sample_weight(&csr, &y, &w)?;
        assert_eq!(fit.class_count(), &array![1., 1.]);
        assert_eq!(fit.feature_count().column(0), array![0.25, 0.75]);
        assert!((fit.feature_log_prob()[[0, 0]].exp() - 0.375).abs() < 1e-14);
        let p = fit.predict_proba(&x)?;
        assert!((p[[0, 0]] - 0.375).abs() < 1e-11);
        assert!((p[[1, 0]] - 0.625).abs() < 1e-11);
        assert_eq!(fit.predict(&csr)?, array![41, 7, 41, 7]);
    }
    Ok(())
}

#[test]
fn a_zero_mass_class_can_arrive_later() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [0., 0.], [3., 2.]];
    let y = array![7, 41, 7, 99];
    let w = array![0.25, 2., 0.5, 0.];
    let q = Features::from(&x).to_csr()?;
    for mut fit in [
        MultinomialNB::default().fit_with_sample_weight(&q, &y, &w)?,
        ComplementNB::default().fit_with_sample_weight(&x, &y, &w)?,
    ] {
        assert_eq!(fit.classes(), &[7, 41, 99]);
        assert_eq!(fit.class_count(), &array![0.75, 2., 0.]);
        assert_eq!(fit.class_log_prior()[2], f64::NEG_INFINITY);
        assert_eq!(fit.feature_count(), &array![[0.5, 0.], [0., 2.], [0., 0.]]);
        let before = fit.predict_proba(&q)?;
        for bad in [
            array![0.],
            array![-1.],
            array![f64::NAN],
            array![1., 2.],
            array![f64::MAX],
        ] {
            assert!(
                fit.partial_fit_with_sample_weight(&array![[3., 2.]], &array![99], &bad)
                    .is_err()
            );
            assert_eq!(fit.predict_proba(&q)?, before);
        }
        fit.partial_fit_with_sample_weight(&array![[3., 2.]], &array![99], &array![0.5])?;
        assert_eq!(fit.class_count(), &array![0.75, 2., 0.5]);
        assert_eq!(fit.feature_count().row(2), array![1.5, 1.]);
    }
    Ok(())
}

#[test]
fn positive_mass_survives_prior_underflow_but_cumulative_overflow_fails() -> Result<()> {
    let x = array![[0., 0.], [0., 0.]];
    let y = array![7, 41];
    let cfg = MultinomialNB::default();
    for bits in [1, 3] {
        let w = array![f64::from_bits(bits), 4.];
        let fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
        assert_eq!(fit.class_log_prior()[0], w[0].ln() - w[1].ln());
        assert!(fit.predict_log_proba(&x)?[[0, 0]].is_finite());
    }
    let w = array![1., f64::MAX];
    let mut fit = cfg.fit_with_sample_weight(&x, &y, &w)?;
    assert!(fit.partial_fit_with_sample_weight(&x, &y, &w).is_err());
    assert_eq!(fit.class_count(), &w);
    Ok(())
}
