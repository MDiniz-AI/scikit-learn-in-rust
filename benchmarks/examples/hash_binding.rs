//! Measure the existing numeric dictionary API across two wheel builds.
//! Each extension travels with its own feature_extraction.py. Only the
//! final transform is retained for comparison against scikit-learn.
use anyhow::{Result, ensure};
use clap::Parser;
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyString},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure};
use std::{collections::BTreeMap, path::PathBuf};

mod paired;

const SEED: u64 = 539;
const ROWS: usize = 65_537;
const FIELDS: usize = 8;

#[derive(Parser)]
struct Args {
    /// Installed _native library beside the matching feature_extraction.py.
    /// Supply the corresponding earlier library via --baseline.
    #[arg(long)]
    extension: PathBuf,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize)]
struct Job {
    width: usize,
    sparse: bool,
    repeats: usize,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    transform: Phase,
    wrapper_sha256: String,
    shared_modules_sha256: String,
    inputs_sha256: String,
    outputs_sha256: String,
    versions: String,
    entries: usize,
}

fn records(py: Python<'_>) -> Result<(Bound<'_, PyList>, String)> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut digest = Sha256::new();
    let names = (0..FIELDS * 1024)
        .map(|j| PyString::new(py, &format!("sensor-{j:04}")))
        .collect::<Vec<_>>();
    let data = PyList::empty(py);
    for i in 0..ROWS {
        let row = PyDict::new(py);
        digest.update(i.to_le_bytes());
        if i % 17 != 0 {
            // Distinct magnitudes ensure exact sums with no cancellation:
            // older builds dropped stored zeros after a collision.
            for field in 0..FIELDS {
                let key = &names[field * 1024 + rng.random_range(0..1024)];
                let value = (1 << field) as f64;
                row.set_item(key, value)?;
                digest.update(key.to_str()?.as_bytes());
                digest.update(value.to_le_bytes());
            }
        }
        data.append(row)?;
    }
    Ok((data, paired::hex(digest)))
}

fn check(actual: &Bound<'_, PyAny>, reference: &Bound<'_, PyAny>, job: &Job) -> Result<String> {
    let mut digest = Sha256::new();
    let mut compare = |a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>| -> Result<()> {
        ensure!(a.getattr("shape")?.eq(b.getattr("shape")?)?);
        ensure!(a.getattr("dtype")?.eq(b.getattr("dtype")?)?);
        let bytes = a.call_method0("tobytes")?;
        ensure!(
            bytes.eq(b.call_method0("tobytes")?)?,
            "different array bytes"
        );
        digest.update(bytes.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes());
        Ok(())
    };
    ensure!(actual.getattr("shape")?.eq((ROWS, job.width))?);
    if job.sparse {
        ensure!(actual.getattr("format")?.eq("csr")?);
        for key in ["indptr", "indices", "data"] {
            compare(&actual.getattr(key)?, &reference.getattr(key)?)?;
        }
    } else {
        compare(actual, &reference.call_method0("toarray")?)?;
    }
    Ok(paired::hex(digest))
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_sibling_module(
        &extension,
        &expected,
        "feature_extraction.py",
        |py, lib, shared_modules_sha256, wrapper_sha256| {
            let versions = format!(
                "CPython {} · NumPy {} · SciPy {} · scikit-learn 1.10.0",
                py.import("platform")?.call_method0("python_version")?,
                py.import("numpy")?.getattr("__version__")?,
                py.import("scipy")?.getattr("__version__")?,
            );
            if job.sparse {
                py.import("scipy.sparse")?;
            }
            let (data, inputs_sha256) = records(py)?;
            let options = PyDict::new(py);
            options.set_item("sparse_output", job.sparse)?;
            let model = lib
                .getattr("FeatureHasher")?
                .call((job.width,), Some(&options))?;
            let (transform, actual) = measure(ROWS, job.repeats, || {
                Ok(model.call_method1("transform", (&data,))?)
            })?;
            // Import and run the independent oracle after the memory and
            // timing passes, even for a one-build repeatability control.
            ensure!(py.import("sklearn")?.getattr("__version__")?.eq("1.10.0")?);
            let reference = py
                .import("sklearn.feature_extraction")?
                .getattr("FeatureHasher")?
                .call1((job.width,))?
                .call_method1("transform", (&data,))?;
            Ok(Trial {
                transform,
                wrapper_sha256,
                shared_modules_sha256,
                inputs_sha256,
                outputs_sha256: check(&actual, &reference, &job)?,
                versions,
                entries: reference.getattr("nnz")?.extract()?,
            })
        },
    )
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let mut args = Args::parse();
    args.pairs.extension = Some(args.extension);
    let jobs = [(16, false), (1 << 20, true)].map(|(width, sparse)| Job {
        width,
        sparse,
        repeats: args.pairs.repeats.get(),
    });
    let sources = Sha256::new()
        .chain_update(include_bytes!("hash_binding.rs"))
        .chain_update(include_bytes!("paired/mod.rs"))
        .chain_update(include_bytes!("../src/binding.rs"))
        .chain_update(include_bytes!("../src/builds.rs"))
        .chain_update(include_bytes!("../src/lib.rs"));
    let mut common = None;
    let mut wrappers = BTreeMap::new();
    let mut outputs = BTreeMap::new();
    args.pairs.run(
        &jobs,
        serde_json::json!({
            "study":"hash-binding-v1", "host":builds::system()?, "rows":ROWS,
            "fields":FIELDS, "seed":SEED, "runner_sources_sha256":paired::hex(sources)
        }),
        |build, round, job, t: &Trial| {
            let shared = (
                t.shared_modules_sha256.clone(),
                t.inputs_sha256.clone(),
                t.versions.clone(),
            );
            ensure!(
                common.get_or_insert_with(|| shared.clone()) == &shared,
                "different inputs or environment"
            );
            let wrapper = wrappers
                .entry(build.to_owned())
                .or_insert_with(|| t.wrapper_sha256.clone());
            ensure!(
                wrapper == &t.wrapper_sha256,
                "wrapper changed within a build"
            );
            let output = (t.outputs_sha256.clone(), t.entries);
            ensure!(
                outputs.entry(job.width).or_insert_with(|| output.clone()) == &output,
                "different outputs"
            );
            println!(
                "{build} round {round}, width {}: {:.3} ms, {} stored entries",
                job.width, t.transform.median_ms, t.entries
            );
            Ok(())
        },
    )
}
