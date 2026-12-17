//! Export immutable source trees without switching the caller's checkout.
//! Only the example is new; both revisions already have the paired runner.
use super::{hex, summarize, worker_hashes};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const BEFORE: &str = "7947be428c621926291adf25a0a84bc769539bfe";
const AFTER: &str = "c1db66d764d7c43c3a1217ee80d71d83ed93a7cd";
const EXAMPLE: &str = "benchmarks/examples/extrema.rs";
const RECORDINGS: [(&str, &str); 3] = [
    (
        "linux",
        "3180438dc9796db0f2fd40100409a2dd5db638f5b34cf7896d58b61ec617f2d6",
    ),
    (
        "macos",
        "79d1c1703d4357addf5f9453e100d2132c6a130d168dcea14fb0501fb43bd478",
    ),
    (
        "m5",
        "d5a935dcc65920cac0f173cc837501138f2cc658df0c4f9676d63a79641aadc4",
    ),
];

// The archived pair pins all samples and executables in seed order.
// A fresh pair can change both binaries but must keep them across seeds.
fn pair(prefix: &str, files: [&[u8]; 2], frozen: Option<[&str; 2]>) -> Result<String> {
    let [a, b]: [Value; 2] = [
        serde_json::from_slice(files[0])?,
        serde_json::from_slice(files[1])?,
    ];
    let hashes = worker_hashes(&a)?;
    ensure!(
        a["order_seed"] == 497
            && b["order_seed"] == 167
            && a["host"] == b["host"]
            && frozen.is_none_or(|workers| workers == hashes)
            && worker_hashes(&b)? == hashes,
        "expected seeds 497 and 167 on the same host and frozen binaries"
    );
    Ok(format!(
        "## {prefix}-497.json\n\n{}\n## {prefix}-167.json\n\n{}\n",
        summarize(&a)?,
        summarize(&b)?
    ))
}

fn recorded(host: &str, digest: &str) -> Result<String> {
    let root = crate::root()?.join("docs/profiles");
    let read = |seed| fs::read(root.join(format!("extrema-{host}-{seed}.json")));
    let (a, b) = (read(497)?, read(167)?);
    ensure!(
        hex(Sha256::new().chain_update(&a).chain_update(&b)) == digest,
        "changed {host} recordings"
    );
    pair(&format!("extrema-{host}"), [&a, &b], None)
}

pub fn archive() -> Result<String> {
    let mut results = String::new();
    for (host, digest) in RECORDINGS {
        results.push_str(&recorded(host, digest)?);
    }
    Ok(results)
}

fn git(args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new("git")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_EDITOR", "true")
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("GIT_NO_REPLACE_OBJECTS", "1")
        .arg("--no-pager")
        .args(args)
        .output()?;
    ensure!(
        output.status.success(),
        "need local history for {BEFORE} and {AFTER}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(output.stdout)
}

fn freeze(dir: &Path, name: &str, revision: &str) -> Result<PathBuf> {
    let worker = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let tree = tempfile::Builder::new().prefix(name).tempdir_in(dir)?;
    let source = git(&[
        "archive",
        "--format=tar",
        revision,
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "benchmarks/Cargo.toml",
        "benchmarks/src",
        "benchmarks/examples",
        "benchmarks/fixtures",
        "bindings",
        "cli",
        "docs/svm.md",
        "examples",
        "notebooks/Cargo.toml",
        "notebooks/src",
        "tools",
    ])?;
    tar::Archive::new(source.as_slice()).unpack(tree.path())?;
    fs::copy(EXAMPLE, tree.path().join(EXAMPLE))?;
    let target = tree.path().join("target");
    eprintln!("Freezing {name} at {revision}");
    crate::run(
        crate::cargo()
            .current_dir(tree.path())
            .env("CARGO_INCREMENTAL", "0")
            .env("CARGO_TARGET_DIR", &target)
            .env("CARGO_BUILD_BUILD_DIR", target.join("build"))
            .args([
                "run",
                "--offline",
                "--quiet",
                "--release",
                "--locked",
                "-p",
                "sklearn-bench",
                "--example",
                "extrema",
                "--",
                "--save-worker",
            ])
            .arg(&worker),
    )?;
    Ok(worker)
}

pub fn run(output: &str) -> Result<()> {
    let changes = git(&[
        "diff",
        "--no-ext-diff",
        "--name-only",
        BEFORE,
        AFTER,
        "--",
        "Cargo.toml",
        "Cargo.lock",
        "src",
        "benchmarks/Cargo.toml",
        "benchmarks/src",
        "benchmarks/examples",
    ])?;
    ensure!(
        changes == b"src/preprocessing/scaling.rs\nsrc/preprocessing/scaling/checkpoint.rs\n",
        "unexpected estimator or measurement changes"
    );
    fs::create_dir(output).context("choose a new directory for both workers and the reports")?;
    let dir = Path::new(output).canonicalize()?;
    let baseline = freeze(&dir, "baseline", BEFORE)?;
    let current = freeze(&dir, "current", AFTER)?;
    let digest =
        |path: &Path| -> Result<String> { Ok(hex(Sha256::new().chain_update(fs::read(path)?))) };
    let hashes = [digest(&baseline)?, digest(&current)?];
    for (seed, rounds) in [("497", "10"), ("167", "12")] {
        let path = dir.join(format!("extrema-{seed}.json"));
        eprintln!("{rounds} rounds, seed {seed}");
        crate::run(
            Command::new(&current)
                .arg("--baseline")
                .arg(&baseline)
                .args([
                    "--threads",
                    "1",
                    "--order-seed",
                    seed,
                    "--rounds",
                    rounds,
                    "--repeats",
                    "7",
                    "--output",
                ])
                .arg(&path)
                .stdout(Stdio::null()),
        )?;
    }
    let (a, b) = (
        fs::read(dir.join("extrema-497.json"))?,
        fs::read(dir.join("extrema-167.json"))?,
    );
    println!(
        "{}",
        pair(
            "extrema",
            [&a, &b],
            Some(hashes.each_ref().map(String::as_str))
        )?
    );
    Ok(())
}
