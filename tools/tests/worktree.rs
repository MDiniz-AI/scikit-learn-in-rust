//! One executable can be reused by Cargo in two checkouts of the same version.
use anyhow::{Result, ensure};
use std::{fs, path::Path, process::Command};

fn launcher(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xtask"));
    cmd.current_dir(dir).env_remove("CARGO_MANIFEST_DIR");
    cmd
}

fn checkout(root: &Path) -> Result<()> {
    fs::create_dir_all(root.join("tools/src"))?;
    fs::write(root.join("Cargo.toml"), "[workspace]\n")?;
    fs::write(
        root.join("tools/Cargo.toml"),
        "[package]\nname = \"xtask\"\n",
    )?;
    Ok(())
}

#[test]
fn shared_launcher_reads_and_writes_only_the_selected_checkout() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let version = env!("CARGO_PKG_VERSION");
    for name in ["release", "feature branch"] {
        let root = scratch.path().join(name);
        checkout(&root)?;
        let body = format!("Notes from {name}.\n\n### Added\n\n- Example.\n");
        fs::write(
            root.join("CHANGELOG.md"),
            format!("## Unreleased\n\n## {version} — 2026-12-16\n\n{body}"),
        )?;
        let notes = launcher(&root.join("tools/src"))
            .arg("release-notes")
            .output()?;
        ensure!(
            notes.status.success(),
            "{}",
            String::from_utf8_lossy(&notes.stderr)
        );
        assert_eq!(
            fs::read_to_string(root.join(format!("target/release-notes-v{version}.md")))?,
            body
        );
    }
    // An explicit --manifest-path can select the other checkout.
    let release = scratch.path().join("release");
    fs::write(release.join("CHANGELOG.md"), "unfinished release")?;
    let output = launcher(&scratch.path().join("feature branch"))
        .env("CARGO_MANIFEST_DIR", release.join("tools"))
        .arg("release-notes")
        .output()?;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("missing ## Unreleased"));
    // A missing checkout must not fall back to writing in the build tree.
    let outside = launcher(scratch.path()).arg("release-notes").output()?;
    assert!(!outside.status.success());
    assert!(!scratch.path().join("target").exists());
    Ok(())
}

#[test]
fn invalid_local_inventory_and_evidence_must_fail_the_check() -> Result<()> {
    let scratch = tempfile::tempdir()?;
    let root = scratch.path();
    checkout(root)?;
    for dir in ["src", "docs/reliability"] {
        fs::create_dir_all(root.join(dir))?;
    }
    let check = |expected: &str| -> Result<()> {
        let run = launcher(root).arg("reliability").output()?;
        let message = String::from_utf8_lossy(&run.stderr);
        ensure!(
            !run.status.success() && message.contains(expected),
            "expected {expected}, got {message}"
        );
        Ok(())
    };
    fs::write(root.join("docs/estimators.json"), "[]")?;
    check("expected the pinned 207-estimator inventory")?;
    fs::write(
        root.join("docs/estimators.json"),
        include_bytes!("../../docs/estimators.json"),
    )?;
    fs::write(
        root.join("docs/reliability/curated.json"),
        "broken evidence",
    )?;
    check("parsing docs/reliability/curated.json")
}
