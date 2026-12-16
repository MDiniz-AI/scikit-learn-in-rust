#![cfg(feature = "serde")]

use serde_json::{Value, from_value, json, to_value};
use sklearn_rust::{
    Matrix, array,
    ensemble::{FittedIsolationForest, IsolationForest},
};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn reload_keeps_the_fitted_missing_direction_and_path_lengths() -> Result {
    let x = Matrix::from_shape_fn((91, 4), |(i, j)| {
        if (i + j) % 5 == 0 {
            f64::NAN
        } else {
            ((i * (j + 3)) % 19) as f64
        }
    });
    let q = array![
        [f64::NAN, 1., 1., 0.],
        [0., 0., f64::NAN, f64::NAN],
        [3., 3., 1., 2.]
    ];
    let config = IsolationForest::new()
        .with_random_state(42)
        .with_n_estimators(13)
        .with_max_samples(Some(29))
        .with_contamination(Some(0.1));
    for fitted in [config.fit(&x)?, config.fit_with_replacement(&x)?] {
        let saved = serde_json::to_vec(&fitted)?;
        let restored: FittedIsolationForest = serde_json::from_slice(&saved)?;
        assert_eq!(restored.max_samples, 29);
        assert_eq!(restored.offset, fitted.offset);
        for data in [&x, &q] {
            assert_eq!(restored.score_samples(data)?, fitted.score_samples(data)?);
            assert_eq!(
                restored.decision_function(data)?,
                fitted.decision_function(data)?
            );
            assert_eq!(restored.predict(data)?, fitted.predict(data)?);
        }
    }
    Ok(())
}

#[test]
fn a_partition_requires_valid_children_and_consistent_leaf_mass() -> Result {
    let fitted =
        IsolationForest::new()
            .with_n_estimators(1)
            .fit(&array![[0.], [0.], [1.], [1.]])?;
    let saved = to_value(fitted)?;
    let root = "/trees/0/nodes/0/Split";
    // Equal child sizes, with no missing value seen when splitting.
    assert_eq!(
        saved.pointer(&format!("{root}/missing_left")),
        Some(&Value::Bool(false))
    );
    for (path, invalid) in [
        ("/trees/0/nodes/0/Split/feature", json!(1)),
        ("/trees/0/nodes/0/Split/right", json!(1)),
        ("/trees/0/nodes/0/Split/right", json!(usize::MAX)),
        ("/trees/0/nodes/0/Split/missing_left", Value::Null),
        ("/trees/0/nodes/1/Leaf/count", json!(0)),
        ("/trees/0/nodes/1/Leaf/count", json!(usize::MAX)),
        ("/trees/0/nodes/2/Leaf/id", json!(0)),
        ("/trees/0/leaves", json!(3)),
        ("/trees/0/nodes", json!([])),
        ("/trees", json!([])),
        ("/width", json!(0)),
        ("/offset", json!(0.01)),
        ("/max_samples", json!(0)),
        ("/max_samples", json!(5)),
    ] {
        let mut bad = saved.clone();
        *bad.pointer_mut(path).unwrap() = invalid;
        assert!(from_value::<FittedIsolationForest>(bad).is_err(), "{path}");
    }
    Ok(())
}
