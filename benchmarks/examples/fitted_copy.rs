//! Compare two compiled extensions on in-memory copies and a pickle control.
//! Each process measures one operation on one already-fitted Ridge model.
use anyhow::{Result, ensure};
use clap::Parser;
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyBytes};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sklearn_bench::{Phase, binding, builds, measure, rss_mib};
use sklearn_rust::{Matrix, Vector};
use std::{collections::BTreeMap, path::PathBuf};

mod paired;

const TRAIN: usize = 2_049;
const NEXT: usize = 67;
const HOLDOUT: usize = 127;
const SEED: u64 = 306;
const PROTOCOL: u8 = 5;

#[derive(Parser)]
struct Args {
    /// Current compiled extension. --baseline and --save-worker also use extensions.
    #[arg(long)]
    extension: PathBuf,
    /// Measure pickle.dumps and pickle.loads in separate fresh processes.
    #[arg(long)]
    split_pickle: bool,
    /// Sample RSS on the first load or after loading and dropping one copy.
    #[arg(long, conflicts_with = "split_pickle")]
    load_control: bool,
    /// Trace live and post-drop RSS, then profile the next load in a fresh
    /// worker for each listed number of prior drops, e.g. 0,1,128.
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["split_pickle", "load_control"])]
    load_after: Vec<usize>,
    #[command(flatten)]
    pairs: paired::Options,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
enum Method {
    Deepcopy,
    Pickle,
    Dumps,
    Loads,
    WarmLoads,
    AfterDrops(usize),
}

#[derive(Serialize, Deserialize)]
struct Job {
    features: usize,
    method: Method,
    repeats: usize,
}

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct Control {
    input_sha256: String,
    before_sha256: String,
    after_sha256: String,
    pickle_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    copy: Phase,
    #[serde(skip_serializing_if = "Option::is_none")]
    load_trace: Option<LoadTrace>,
    sources_sha256: String,
    versions: String,
    pickle_bytes: usize,
    outcome: Control,
}

#[derive(Serialize, Deserialize)]
struct LoadTrace {
    start_mib: f64,
    live_mib: Vec<f64>,
    dropped_mib: Vec<f64>,
}

fn trace_drops<'py>(
    py: Python<'py>,
    n: usize,
    load: impl Fn() -> Result<Bound<'py, PyAny>>,
) -> Result<LoadTrace> {
    // Import in the zero-drop control too. Allocate the trace before
    // sampling so an expanding log can't look like retained model data.
    let weakref = py.import("weakref")?.getattr("ref")?;
    let buffer = || -> Result<Vec<f64>> {
        let mut v = Vec::new();
        v.try_reserve_exact(n)?;
        v.resize(n, 0.);
        Ok(v)
    };
    let mut live_mib = buffer()?;
    let mut dropped_mib = buffer()?;
    let start_mib = rss_mib()?;
    for i in 0..n {
        let model = load()?;
        let weak = weakref.call1((&model,))?;
        live_mib[i] = rss_mib()?;
        drop(model);
        // Do not force collection or retain a strong reference to the copy.
        ensure!(
            weak.call0()?.is_none(),
            "wrapper still alive after drop {}",
            i + 1
        );
        dropped_mib[i] = rss_mib()?;
    }
    Ok(LoadTrace {
        start_mib,
        live_mib,
        dropped_mib,
    })
}

fn features(seed: u64, rows: usize, width: usize) -> Matrix {
    let mut rng = StdRng::seed_from_u64(seed);
    Matrix::from_shape_fn((rows, width), |_| rng.random_range(-1.0..1.0))
}

fn targets(x: &Matrix) -> Vector {
    &x.column(0) * 2. - x.column(1) + 0.25
}

fn worker((extension, expected, job): (PathBuf, String, Job)) -> Result<Trial> {
    binding::with_extension(&extension, &expected, |py, lib, sources_sha256| {
        for name in [
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ] {
            ensure!(std::env::var(name).as_deref() == Ok("1"), "set {name}=1");
        }
        let versions = format!(
            "CPython {} · NumPy {}",
            py.import("platform")?.call_method0("python_version")?,
            py.import("numpy")?.getattr("__version__")?
        );
        let x = features(SEED, TRAIN, job.features);
        let next = features(SEED + 1, NEXT, job.features);
        let q = features(SEED + 2, HOLDOUT, job.features);
        let (y, z) = (targets(&x), targets(&next));
        let input_sha256 =
            builds::hash_values(x.iter().chain(&y).chain(&next).chain(&z).chain(&q).copied());
        let line = lib
            .getattr("Ridge")?
            .call0()?
            .call_method1("partial_fit", (x.into_pyarray(py), y.into_pyarray(py)))?;
        let q = q.into_pyarray(py);
        let predictions = |model: &Bound<'_, PyAny>| -> Result<String> {
            let values: Vec<f64> = model.call_method1("predict", (&q,))?.extract()?;
            ensure!(values.len() == HOLDOUT && values.iter().all(|v| v.is_finite()));
            Ok(builds::hash_values(values))
        };
        let before_sha256 = predictions(&line)?;
        let deepcopy = py.import("copy")?.getattr("deepcopy")?;
        let pickle = py.import("pickle")?;
        let dumps = pickle.getattr("dumps")?;
        let loads = pickle.getattr("loads")?;
        let save = || -> Result<_> { Ok(dumps.call1((&line, PROTOCOL))?) };
        let mut load_trace = None;
        // Keep the load input resident before the RSS baseline. For save,
        // do not construct a second fitted model until measurement ends.
        let (copy, saved, other) = match job.method {
            Method::Dumps => {
                let (phase, saved) = measure(1, job.repeats, save)?;
                let other = loads.call1((&saved,))?;
                (phase, saved, other)
            }
            Method::Loads | Method::WarmLoads | Method::AfterDrops(_) => {
                let saved = save()?;
                let load = || Ok(loads.call1((&saved,))?);
                // Only vary the untimed prefix. Every case samples one
                // more load for peak RSS before timing subsequent calls.
                if matches!(job.method, Method::WarmLoads) {
                    drop(load()?);
                }
                if let Method::AfterDrops(n) = job.method {
                    load_trace = Some(trace_drops(py, n, load)?);
                }
                let (phase, other) = measure(1, job.repeats, load)?;
                (phase, saved, other)
            }
            Method::Deepcopy => {
                let (phase, other) = measure(1, job.repeats, || Ok(deepcopy.call1((&line,))?))?;
                (phase, save()?, other)
            }
            Method::Pickle => {
                let (phase, other) = measure(1, job.repeats, || Ok(loads.call1((save()?,))?))?;
                (phase, save()?, other)
            }
        };

        // Check both prediction buffers and the state used only by the next fit.
        ensure!(
            predictions(&other)? == before_sha256,
            "copied predictions changed"
        );
        ensure!(
            !other.getattr("_stats")?.is(line.getattr("_stats")?),
            "shared statistics"
        );
        let bytes = saved.cast::<PyBytes>().map_err(PyErr::from)?.as_bytes();
        let pickle_sha256 = paired::hex(Sha256::new().chain_update(bytes));
        let batch = (next.into_pyarray(py), z.into_pyarray(py));
        other.call_method1("partial_fit", batch.clone())?;
        let after_sha256 = predictions(&other)?;
        ensure!(after_sha256 != before_sha256, "ineffective update");
        ensure!(
            predictions(&line)? == before_sha256,
            "copy changed original"
        );
        line.call_method1("partial_fit", batch)?;
        ensure!(
            predictions(&line)? == after_sha256,
            "resumed update changed"
        );
        Ok(Trial {
            copy,
            load_trace,
            sources_sha256,
            versions,
            pickle_bytes: bytes.len(),
            outcome: Control {
                input_sha256,
                before_sha256,
                after_sha256,
                pickle_sha256,
            },
        })
    })
}

fn main() -> Result<()> {
    if paired::worker(worker)? {
        return Ok(());
    }
    let mut args = Args::parse();
    args.pairs.extension = Some(args.extension);
    let methods = if !args.load_after.is_empty() {
        ensure!(
            args.load_after.windows(2).all(|w| w[0] < w[1]),
            "list prior load counts once each, in increasing order"
        );
        args.load_after
            .into_iter()
            .map(Method::AfterDrops)
            .collect()
    } else if args.load_control {
        vec![Method::Loads, Method::WarmLoads]
    } else if args.split_pickle {
        vec![Method::Dumps, Method::Loads]
    } else {
        vec![Method::Deepcopy, Method::Pickle]
    };
    let mut jobs = Vec::new();
    for features in [8, 128, 1024] {
        for &method in &methods {
            jobs.push(Job {
                features,
                method,
                repeats: args.pairs.repeats.get(),
            });
        }
    }
    let mut controls = BTreeMap::new();
    let mut package = None;
    args.pairs.run(
        &jobs,
        serde_json::json!({
            "system": builds::system()?, "seeds": [SEED, SEED+1, SEED+2],
            "train": TRAIN, "next": NEXT, "holdout": HOLDOUT, "blas_threads": 1,
            "pickle_protocol": PROTOCOL
        }),
        |build, round, job, t: &Trial| {
            let (sources, versions) =
                package.get_or_insert_with(|| (t.sources_sha256.clone(), t.versions.clone()));
            ensure!(
                *sources == t.sources_sha256 && *versions == t.versions,
                "Python package changed"
            );
            let (control, size) = controls
                .entry(job.features)
                .or_insert_with(|| (t.outcome.clone(), t.pickle_bytes));
            ensure!(
                *control == t.outcome && *size == t.pickle_bytes,
                "inputs, predictions or saved state changed"
            );
            println!(
                "{build} round {round}, {} features, {:?}: {:.4} ms ({:.2} MiB peak)",
                job.features, job.method, t.copy.median_ms, t.copy.peak_mib
            );
            Ok(())
        },
    )
}
