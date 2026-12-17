//! Opt-in reference runs. Keep the user's installed extension out of the
//! experiment, including when Cargo builds outside the checkout's target/.
use crate::{limit_threads, prepare, reference_env, run};
use anyhow::{Result, ensure};
use clap::Parser;
use sklearn_bench::{cache, interpreter};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn worker() -> Result<Command> {
    let mut cmd = Command::new(prepare(false)?);
    reference_env(&mut cmd)?;
    limit_threads(&mut cmd, 1);
    cmd.env("PYTHONDONTWRITEBYTECODE", "1");
    Ok(cmd)
}

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask notebook-check",
    about = "Check staged charts against independent calculations. Run `cargo xtask notebooks` first."
)]
struct Notebooks {
    /// Notebook ID, e.g. ridge-cv. Omit to check every notebook.
    book: Option<String>,
    /// Replace the complete reference archive after committing the fixtures and checker.
    #[arg(long, conflicts_with = "book")]
    record: bool,
}

pub fn notebooks() -> Result<()> {
    let args = Notebooks::parse_from(env::args().skip(1));
    let staged = Path::new("target/notebooks");
    ensure!(staged.is_dir(), "run `cargo xtask notebooks` first");
    if let Some(id) = &args.book {
        ensure!(
            id.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
                && staged.join(format!("{id}.json")).is_file(),
            "unknown or unstaged notebook: {id}"
        );
    }
    let mut cmd = worker()?;
    cmd.arg("__notebook_check");
    if let Some(id) = args.book {
        cmd.args(["--book", &id]);
    } else if args.record {
        cmd.arg("--record");
    }
    run(&mut cmd)
}

#[derive(Parser)]
#[command(
    bin_name = "cargo xtask permutation",
    about = "Measure the cost of shuffling age, its copy and a noise feature. Requires the verified Adult cache."
)]
struct Permutation {
    /// Save a new study to FILE instead of standard output.
    #[arg(long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// Refit and check the historical control and each supplied report.
    #[arg(long, num_args = 1.., value_name = "FILE", conflicts_with = "output")]
    check: Vec<PathBuf>,
}

pub fn permutation() -> Result<()> {
    let args = Permutation::parse_from(env::args().skip(1));
    if let Some(path) = &args.output {
        ensure!(
            !path.try_exists()?,
            "choose a new report file: {}",
            path.display()
        );
    }
    for path in &args.check {
        ensure!(path.is_file(), "missing study: {}", path.display());
    }
    cache::ADULT.verify()?;
    let mut cmd = worker()?;
    let package = tempfile::tempdir()?;
    build_binding(package.path())?;
    if args.check.is_empty() {
        // The experiment verifies the cached files again just before loading them.
        cmd.env("SKLEARN_BENCH", env::current_exe()?)
            .arg("__permutation");
    } else {
        cmd.arg("__check_permutation");
    }
    cmd.arg(package.path().canonicalize()?);
    if let Some(path) = args.output {
        cmd.arg("--output").arg(path);
    }
    run(cmd.args(args.check))
}

fn build_binding(root: &Path) -> Result<()> {
    let mut cargo = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cargo
        .env("PYO3_PYTHON", env::current_dir()?.join(interpreter()))
        .env("PYO3_BUILD_EXTENSION_MODULE", "1")
        .args([
            "rustc",
            "--quiet",
            "--release",
            "--locked",
            "-p",
            "sklearn-rust-python",
            "--lib",
        ]);
    #[cfg(target_os = "macos")]
    cargo.args(["--", "-C", "link-arg=-Wl,-undefined,dynamic_lookup"]);
    run(&mut cargo)?;

    let package = root.join("sklearn_rust");
    fs::create_dir(&package)?;
    for entry in fs::read_dir("python/sklearn_rust")? {
        let file = entry?;
        if file.path().extension().is_some_and(|s| s == "py") {
            fs::copy(file.path(), package.join(file.file_name()))?;
        }
    }
    // Both release artifacts use the active Cargo target directory.
    let lib = env::current_exe()?.with_file_name(format!(
        "{}_native{}",
        env::consts::DLL_PREFIX,
        env::consts::DLL_SUFFIX
    ));
    let name = if cfg!(windows) {
        "_native.pyd"
    } else {
        "_native.so"
    };
    fs::copy(lib, package.join(name))?;
    Ok(())
}
