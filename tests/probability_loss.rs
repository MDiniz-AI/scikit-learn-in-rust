use sklearn_rust::{
    Axis, Result, array,
    metrics::native::{ProbabilityLoss::*, binary_log_loss, brier_score_loss, probability_loss},
};

#[test]
fn one_column_matches_streaming_metrics_and_two_column_controls() -> Result<()> {
    let y = array![1, 0, 1, 0];
    let p = array![0.75, 1., 0., 0.25];
    let m = p.clone().insert_axis(Axis(1));
    let both = array![[0.25, 0.75], [0., 1.], [1., 0.], [0.75, 0.25]];
    for probabilities in [&m, &both] {
        let log = Log {
            epsilon: f64::EPSILON,
            normalize: true,
        };
        let brier = Brier {
            scale_by_half: true,
        };
        assert_eq!(
            probability_loss(&y, probabilities, None, log)?,
            binary_log_loss(&y, &p)?
        );
        assert_eq!(
            probability_loss(&y, probabilities, None, brier)?,
            brier_score_loss(&y, &p)?
        );
    }
    Ok(())
}

#[test]
fn weighted_rows_use_all_columns_for_brier_and_only_the_observed_column_for_log() -> Result<()> {
    let y = array![2, 0, 1];
    let p = array![[0., 0.25, 0.75], [0.5, 0.25, 0.25], [0., 0., 1.]];
    let mut weights = array![0., 1., 3.];
    weights.invert_axis(Axis(0));
    let score = |loss| probability_loss(&y, &p, Some(&weights), loss);
    assert_eq!(
        score(Brier {
            scale_by_half: false
        })?,
        (3. * 0.125 + 0.375) / 4.
    );
    let log = |normalize| Log {
        normalize,
        epsilon: f64::EPSILON,
    };
    let sum = -3. * 0.75_f64.ln() - 0.5_f64.ln();
    assert_eq!(score(log(false))?, sum);
    assert_eq!(score(log(true))?, sum / 4.);
    let huge = array![0., 0., f64::MAX];
    assert_eq!(
        probability_loss(&y, &p, Some(&huge), log(true))?,
        -f64::EPSILON.ln()
    );
    assert!(probability_loss(&y, &p, Some(&huge), log(false)).is_err());
    Ok(())
}

#[test]
fn validate_every_column_even_for_rows_with_no_mass() {
    let y = array![0, 1];
    let mut p = array![[1., 0.], [0., 1.]];
    let loss = Log {
        epsilon: f64::EPSILON,
        normalize: true,
    };
    for w in [
        array![1.],
        array![1., -1.],
        array![0., 0.],
        array![0., f64::NAN],
    ] {
        assert!(probability_loss(&y, &p, Some(&w), loss).is_err());
    }
    assert!(probability_loss(&array![0, 2], &p, None, loss).is_err());
    for bad in [-0.1, 1.1, f64::INFINITY, f64::NAN] {
        p[[1, 0]] = bad;
        assert!(probability_loss(&y, &p, Some(&array![1., 0.]), loss).is_err());
    }
}
