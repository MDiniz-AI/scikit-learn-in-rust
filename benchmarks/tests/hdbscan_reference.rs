#![cfg(feature = "reference")]

use anyhow::{Error, Result};
use numpy::ToPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    Axis, array,
    cluster::{ClusterCenters, HDBSCAN},
};

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn nonfinite_rows_do_not_enter_memberships_or_centers() -> Result<()> {
    let x = array![
        [0.],
        [f64::NAN],
        [0.01],
        [0.04],
        [0.05],
        [10.],
        [10.01],
        [f64::INFINITY],
        [10.04],
        [10.05]
    ];
    let rows = [0, 2, 3, 4, 5, 6, 8, 9];
    let ours = HDBSCAN {
        min_samples: Some(2),
        store_centers: Some(ClusterCenters::Both),
        ..HDBSCAN::new(2)
    }
    .fit(&x)
    .map_err(Error::msg)?;
    assert_eq!((ours.labels[1], ours.labels[7]), (-3, -2));
    assert!(ours.probabilities[1].is_nan());
    assert_eq!(ours.probabilities[7], 0.);
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        // The pin can index a finite-only array with the original row IDs
        // while computing centers. Give it exactly the eight valid rows.
        let kw = PyDict::new(py);
        kw.set_item("min_samples", 2)?;
        kw.set_item("min_cluster_size", 2)?;
        kw.set_item("store_centers", "both")?;
        let fit = py
            .import("sklearn.cluster")?
            .getattr("HDBSCAN")?
            .call((), Some(&kw))?
            .call_method1("fit", (x.select(Axis(0), &rows).to_pyarray(py),))?;
        let labels: Vec<isize> = fit.getattr("labels_")?.extract()?;
        let probabilities: Vec<f64> = fit.getattr("probabilities_")?.extract()?;
        let centroids: Vec<Vec<f64>> = fit.getattr("centroids_")?.extract()?;
        let medoids: Vec<Vec<f64>> = fit.getattr("medoids_")?.extract()?;
        let means = ours.centroids.unwrap();
        let centers = ours.medoids.unwrap();
        // Each 0.01-wide pair survives the 0.03 gap to its nearest pair.
        assert_eq!((means.nrows(), centroids.len()), (4, 4));
        for (i, &row) in rows.iter().enumerate() {
            for (j, &other) in rows.iter().enumerate() {
                assert_eq!(ours.labels[row] == ours.labels[other], i / 2 == j / 2);
                assert_eq!(labels[i] == labels[j], i / 2 == j / 2);
            }
            assert!((ours.probabilities[row] - probabilities[i]).abs() < 1e-12);
            let (a, b) = (ours.labels[row] as usize, labels[i] as usize);
            assert!((means[[a, 0]] - centroids[b][0]).abs() < 1e-12);
            assert_eq!(centers[[a, 0]], medoids[b][0]);
        }
        Ok(())
    })
}
