//! Deterministic native control for the dense multinomial logistic kernels.
use sklearn_rust::{Labels, Matrix, Result, Vector, linear_model::LogisticRegression};
use std::{hint::black_box, time::Instant};

fn milliseconds<T>(mut f: impl FnMut() -> T) -> [f64; 5] {
    black_box(f());
    std::array::from_fn(|_| {
        let start = Instant::now();
        let output = black_box(f());
        let elapsed = start.elapsed();
        drop(output);
        elapsed.as_secs_f64() * 1000.
    })
}

#[test]
#[ignore = "release-mode profiling; run with RAYON_NUM_THREADS=1"]
fn multinomial_phases() -> Result<()> {
    for (n, p, classes) in [
        (1027, 13, 3),
        (4097, 54, 4),
        (4097, 54, 5),
        (2051, 561, 6),
        (8195, 54, 7),
        (4097, 54, 8),
        (4097, 54, 9),
    ] {
        let x = Matrix::from_shape_fn((n, p), |(i, j)| {
            ((i * j + 37 * i + 13 * j) % 251) as f64 / 128. - 1.
        });
        let y = Labels::from_shape_fn(n, |i| (i * 47 + i / 11) % classes);
        let weights = Vector::from_shape_fn(n, |i| (i % 17) as f64 / 8.);
        let cfg = LogisticRegression::new().with_max_iter(6).with_tol(1e-12);
        let fit = || cfg.fit_with_sample_weight(&x, &y, &weights).unwrap();
        let model = fit();
        // Column-major inputs traverse the scalar training and query paths.
        let control = x.t().as_standard_layout().into_owned().reversed_axes();
        let direct = cfg.fit_with_sample_weight(&control, &y, &weights)?;
        assert_eq!(model.weight_matrix(), direct.weight_matrix());
        assert_eq!(model.intercept_vec(), direct.intercept_vec());
        assert_eq!(model.n_iter, direct.n_iter);
        assert_eq!(model.loss, direct.loss);
        assert_eq!(model.gradient_norm, direct.gradient_norm);
        assert_eq!(model.predict_proba(&x)?, direct.predict_proba(&control)?);
        let fit_ms = milliseconds(fit);
        let score_ms = milliseconds(|| model.decision_function(&x).unwrap());
        let predict_ms = milliseconds(|| model.predict_proba(&x).unwrap());
        println!(
            "{{\"shape\":[{n},{p},{classes}],\"steps\":{},\"fit_ms\":{fit_ms:?},\
             \"score_ms\":{score_ms:?},\"predict_ms\":{predict_ms:?}}}",
            model.n_iter
        );
    }
    Ok(())
}
