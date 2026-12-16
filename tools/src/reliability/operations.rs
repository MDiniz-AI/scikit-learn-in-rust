//! Archive evidence, not a claim about the currently checked-out build.
use super::{checked_path, read_json, valid_date};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
struct Report {
    date: String,
    revision: String,
    reference_version: String,
    runtime: String,
    records: Vec<Measurement>,
}

#[derive(Deserialize)]
struct Measurement {
    models: Vec<String>,
    case: String,
    operation: String,
    representation: String,
    fixture: String,
    fixture_sha256: String,
    tolerance: f64,
    observed: f64,
    reason: Option<String>,
    rust: Vec<f64>,
    reference: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub(super) struct Operation {
    pub case: String,
    pub outcome: &'static str,
    operation: String,
    representation: String,
    fixture_sha256: String,
    tolerance: f64,
    observed: f64,
    reason: Option<String>,
    date: String,
    revision: String,
    reference_version: String,
    runtime: String,
    report: String,
}

fn hex_id(value: &str, size: usize) -> bool {
    value.len() == size && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn digest(input: &str) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(input.as_bytes()) {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

impl Measurement {
    fn outcome(&self) -> Result<&'static str> {
        ensure!(
            matches!(
                self.case.as_str(),
                "ordinary" | "difficult" | "invalid" | "pipeline" | "stochastic"
            ) && !self.operation.trim().is_empty()
                && !self.representation.trim().is_empty()
                && !self.models.is_empty()
                && (self.case == "pipeline") == (self.models.len() > 1),
            "invalid operation or composition"
        );
        let input: serde_json::Value = serde_json::from_str(&self.fixture)?;
        ensure!(
            input.get("x").is_some_and(serde_json::Value::is_array)
                && self.fixture_sha256 == digest(&self.fixture),
            "missing inputs or incorrect fixture digest"
        );
        ensure!(
            !self.rust.is_empty()
                && self.rust.len() == self.reference.len()
                && self.tolerance.is_finite()
                && self.tolerance >= 0.
                && self.observed.is_finite()
                && self
                    .rust
                    .iter()
                    .chain(&self.reference)
                    .all(|v| v.is_finite()),
            "invalid paired responses or tolerance"
        );
        let gap = self
            .rust
            .iter()
            .zip(&self.reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        ensure!(
            gap == self.observed,
            "observed gap differs from raw responses"
        );
        if self.case == "invalid" {
            ensure!(
                self.tolerance == 0.
                    && self.reference == [1.]
                    && (self.rust == [0.] || self.rust == [1.]),
                "invalid case needs a reference rejection and binary outcome"
            );
        }
        if let Some(reason) = &self.reason {
            ensure!(
                gap > self.tolerance && !reason.trim().is_empty(),
                "a known difference needs an observed discrepancy and reason"
            );
            Ok("known difference")
        } else if gap > self.tolerance {
            Ok("failed")
        } else {
            Ok("passed")
        }
    }
}

pub(super) fn load(paths: &[String]) -> Result<BTreeMap<String, Vec<Operation>>> {
    let mut rows = BTreeMap::<String, Vec<Operation>>::new();
    let mut seen = BTreeSet::new();
    for path in paths {
        ensure!(
            path.strip_prefix("docs/reliability/runs/operations-")
                .is_some_and(|s| !s.contains('/') && s.ends_with(".json")),
            "unexpected operation report location"
        );
        checked_path(path)?;
        let report: Report = read_json(path)?;
        ensure!(
            valid_date(&report.date)
                && hex_id(&report.revision, 40)
                && !report.runtime.trim().is_empty()
                && !report.records.is_empty()
                && report.reference_version.split('.').count() == 3
                && report
                    .reference_version
                    .split('.')
                    .all(|s| s.parse::<u32>().is_ok()),
            "missing run or invalid provenance: {path}"
        );
        for item in report.records {
            let outcome = item.outcome()?;
            for name in item.models {
                ensure!(
                    seen.insert((
                        name.clone(),
                        report.revision.clone(),
                        item.case.clone(),
                        item.operation.clone(),
                        item.fixture_sha256.clone()
                    )),
                    "duplicate operation: {name}"
                );
                rows.entry(name).or_default().push(Operation {
                    case: item.case.clone(),
                    outcome,
                    operation: item.operation.clone(),
                    representation: item.representation.clone(),
                    fixture_sha256: item.fixture_sha256.clone(),
                    tolerance: item.tolerance,
                    observed: item.observed,
                    reason: item.reason.clone(),
                    date: report.date.clone(),
                    revision: report.revision.clone(),
                    reference_version: report.reference_version.clone(),
                    runtime: report.runtime.clone(),
                    report: path.clone(),
                });
            }
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_tampered_inputs_and_outcomes() {
        let fixture = r#"{"x":[[1]]}"#.to_owned();
        let mut sample = Measurement {
            models: vec!["linear_model.RidgeClassifier".into()],
            case: "ordinary".into(),
            operation: "predict".into(),
            representation: "dense".into(),
            fixture_sha256: digest(&fixture),
            fixture,
            tolerance: 0.,
            observed: 0.,
            reason: None,
            rust: vec![1.],
            reference: vec![1.],
        };
        assert_eq!(sample.outcome().unwrap(), "passed");
        sample.rust[0] = 2.;
        assert!(sample.outcome().is_err());
        sample.observed = 1.;
        assert_eq!(sample.outcome().unwrap(), "failed");
        sample.reason = Some(" ".into());
        assert!(sample.outcome().is_err());
        sample.reason = Some("different tie policy".into());
        assert_eq!(sample.outcome().unwrap(), "known difference");
        sample.fixture.push(' ');
        assert!(sample.outcome().is_err());
    }
}
