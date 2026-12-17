//! Exercise the offline boundary without downloading data or starting a fitter.
use std::{fs, path::Path, process::Command};

fn reject(root: &Path, args: &[&str], reason: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_sklearn-bench"))
        .current_dir(root)
        .env("PATH", "")
        .args(args)
        .output()
        .unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && message.contains(reason),
        "{message}"
    );
}

#[test]
fn a_study_cannot_replace_a_report_or_fit_with_a_damaged_cache() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let report = root.join("study.json");
    fs::write(&report, "saved").unwrap();
    reject(
        root,
        &["permutation", "--output", "study.json"],
        "choose a new report",
    );
    let adult = root.join("target/datasets/adult");
    fs::create_dir_all(&adult).unwrap();
    fs::write(adult.join("adult.data"), "truncated").unwrap();
    for flag in ["--check", "--output"] {
        let name = if flag == "--check" {
            "study.json"
        } else {
            "new.json"
        };
        reject(
            root,
            &["permutation", flag, name],
            "cargo xtask dataset fetch adult",
        );
    }
    assert_eq!(fs::read_to_string(report).unwrap(), "saved");
    assert!(!root.join("new.json").exists());
    assert_eq!(
        fs::read_to_string(adult.join("adult.data")).unwrap(),
        "truncated"
    );
}

#[test]
fn a_single_notebook_cannot_replace_the_archive() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::create_dir_all(root.join("target/notebooks")).unwrap();
    fs::write(root.join("target/notebooks/ridge-cv.json"), "{}").unwrap();
    reject(
        root,
        &["notebook-check", "ridge-cv", "--record"],
        "cannot be used with",
    );
    reject(
        root,
        &["notebook-check", "../notebooks/ridge-cv"],
        "unknown or unstaged",
    );
}
