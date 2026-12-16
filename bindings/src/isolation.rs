use super::{X, invalid, state};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use sklearn_rust::ensemble::{FittedIsolationForest, IsolationForest};

#[pyclass(frozen, module = "sklearn_rust._native")]
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Isolation(FittedIsolationForest);

#[pymethods]
impl Isolation {
    #[new]
    fn new(
        py: Python<'_>,
        x: X<'_>,
        n_estimators: usize,
        max_samples: Option<usize>,
        contamination: Option<f64>,
        seed: u64,
    ) -> PyResult<Self> {
        let x = x.as_array().to_owned();
        py.detach(|| {
            IsolationForest::new()
                .with_n_estimators(n_estimators)
                .with_max_samples(max_samples)
                .with_contamination(contamination)
                .with_random_state(seed)
                .fit_with_replacement(&x)
        })
        .map(Self)
        .map_err(invalid)
    }

    fn __deepcopy__(&self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> Self {
        py.detach(|| Self(self.0.clone()))
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<state::Reduction<'py>> {
        state::reduce(py, self)
    }

    fn predict<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<isize>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| {
                self.0
                    .predict(&x)
                    .map(|labels| labels.mapv_into_any(|v| v as isize))
            })
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn decision_function<'py>(
        &self,
        py: Python<'py>,
        x: X<'_>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.decision_function(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    fn score_samples<'py>(&self, py: Python<'py>, x: X<'_>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.as_array().to_owned();
        Ok(py
            .detach(|| self.0.score_samples(&x))
            .map_err(invalid)?
            .into_pyarray(py))
    }

    #[getter]
    fn offset(&self) -> f64 {
        self.0.offset
    }

    #[getter]
    fn max_samples(&self) -> usize {
        self.0.max_samples
    }
}
