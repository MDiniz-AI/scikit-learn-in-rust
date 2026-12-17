#![cfg(feature = "reference")]

//! Compare row boundaries and every stored bit. The wide case would need
//! over 128 GiB if a worker tried to construct a dense f64 matrix.
use anyhow::{Error, Result, ensure};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList},
};
use sklearn_rust::feature_extraction::FeatureHasher;

const ROWS: usize = 65_539;

fn rows() -> impl Iterator<Item = Vec<(Vec<u8>, f64)>> {
    (0..ROWS).map(|i| {
        let key = format!("order-東京-{i}").into_bytes();
        match i % 13 {
            0 => Vec::new(),
            1 => vec![(key, -0.)],
            2 => vec![(key.clone(), 2.), (key, -2.)],
            _ => vec![
                (key.clone(), 1.25),
                (b"\x80\xff".to_vec(), -0.75),
                (key, -0.25),
                (i.to_le_bytes().to_vec(), (i % 17) as f64 / 8.),
                (b"door\0bell".to_vec(), -1.),
            ],
        }
    })
}

#[test]
#[ignore = "requires the pinned scikit-learn reference environment"]
fn streamed_pairs_match_even_when_two_readings_cancel() -> Result<()> {
    Python::initialize();
    Python::attach(|py| -> Result<()> {
        ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
        let reference = py
            .import("sklearn.feature_extraction")?
            .getattr("FeatureHasher")?;
        let query = PyList::empty(py);
        for row in rows() {
            query.append(
                row.iter()
                    .map(|(k, v)| (PyBytes::new(py, k), v))
                    .collect::<Vec<_>>(),
            )?;
        }
        for width in [1, 257, 262_147] {
            for signed in [true, false] {
                let actual = FeatureHasher(width)
                    .transform_pairs(rows(), signed)
                    .map_err(Error::msg)?;
                let opts = PyDict::new(py);
                opts.set_item("input_type", "pair")?;
                opts.set_item("alternate_sign", signed)?;
                let expected = reference
                    .call((width,), Some(&opts))?
                    .call_method1("transform", (&query,))?;
                assert_eq!(
                    actual.shape(),
                    expected.getattr("shape")?.extract::<(usize, usize)>()?
                );
                let (offsets, ids, values) = actual.into_parts();
                assert_eq!(
                    offsets,
                    expected.getattr("indptr")?.extract::<Vec<usize>>()?
                );
                assert_eq!(ids, expected.getattr("indices")?.extract::<Vec<usize>>()?);
                let data = expected.getattr("data")?.extract::<Vec<f64>>()?;
                assert_eq!(data.len(), values.len());
                for (a, b) in data.iter().zip(&values) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                let zeros = values.iter().filter(|&&v| v == 0.).count();
                ensure!(zeros >= ROWS / 13);
                println!(
                    "{ROWS} × {width}, alternate_sign={signed}: {} entries, {zeros} stored zeros",
                    values.len()
                );
            }
        }
        Ok(())
    })
}
