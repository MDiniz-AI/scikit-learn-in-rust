//! An installed vocabulary has two moving parts: the wrapper and the
//! extension. A control must load the chosen pair in both schedule slots.
use super::{check_rate, ratios, sha256, side};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) fn same_answers(a: &Value, b: &Value) -> bool {
    [
        "inputs_sha256",
        "vocabulary_sha256",
        "query_sha256",
        "csr_sha256",
        "query_entries",
        "max_abs_error",
        "shared_modules_sha256",
        "versions",
    ]
    .iter()
    .all(|key| a[key] == b[key])
}

pub(super) fn schedule(report: &Value) -> Result<()> {
    let repeat = report.get("repeat");
    let host = if let Some(repeat) = repeat {
        ensure!(report.get("host").is_none(), "ambiguous control host");
        &repeat["source_host"]
    } else {
        &report["host"]
    };
    ensure!(
        report["study"] == "dense-query-v1"
            && report["artifact"] == "extension"
            && report["rows"] == 32768
            && report["holdout"] == 8193
            && report["fields"] == 8
            && report["seeds"] == json!([552, 553])
            && report["order_seed"] == 562
            && report["threads"] == 1
            && host.as_str().is_some_and(|s| s.ends_with(" · release")),
        "expected the registered dense query study"
    );
    sha256(&report["runner_sha256"])?;
    sha256(&report["runner_sources_sha256"])?;
    let builds = super::worker_hashes(repeat.unwrap_or(report))?;
    let fixed = repeat.map(side).transpose()?;
    let runs = report["runs"].as_array().context("missing runs")?;
    ensure!(runs.len() == 120, "expected ten rounds of six pairs");
    let mut cases = BTreeMap::new();
    let mut wrappers = [None; 2];
    let mut inputs = BTreeMap::new();
    let mut common = None;
    for (i, row) in runs.iter().enumerate() {
        let round = (i / 12 + 1) as u64;
        let job = &row["job"];
        let slot = side(row)?;
        let build = fixed.unwrap_or(slot);
        let output = job["output"].as_str().context("missing output")?;
        let width = job["width"].as_u64().context("missing width")?;
        ensure!(
            row["round"] == round
                && runs[i / 2 * 2]["job"] == *job
                && matches!(output, "count_i64" | "count_f64" | "tfidf_f64")
                && matches!(width, 32 | 512)
                && job["repeats"] == 7
                && job.as_object().is_some_and(|m| m.len() == 3),
            "unexpected query or schedule at worker {}",
            i + 1
        );
        let result = &row["result"];
        let wrapper = sha256(&result["wrapper_sha256"])?;
        let input = sha256(&result["inputs_sha256"])?;
        let env = (
            sha256(&result["shared_modules_sha256"])?,
            result["versions"].as_str().context("missing versions")?,
        );
        ensure!(
            result["extension_sha256"] == builds[build]
                && *wrappers[build].get_or_insert(wrapper) == wrapper
                && *inputs.entry(width).or_insert(input) == input
                && *common.get_or_insert(env) == env,
            "extension, wrapper, input or environment changed"
        );
        for key in ["vocabulary_sha256", "query_sha256", "csr_sha256"] {
            sha256(&result[key])?;
        }
        let (first, order) = cases.entry((output, width)).or_insert((result, Vec::new()));
        let phase = &result["transform"];
        let limit = if output == "tfidf_f64" { 1e-13 } else { 0. };
        ensure!(
            same_answers(first, result)
                && result["query_entries"] == if width == 32 { 46995 } else { 51109 }
                && result["max_abs_error"]
                    .as_f64()
                    .is_some_and(|e| (0. ..=limit).contains(&e))
                && phase["trials_ms"].as_array().is_some_and(|a| a.len() == 7),
            "different query results or missing measurements"
        );
        check_rate(phase, 8193)?;
        order.push((round, slot));
    }
    ensure!(
        cases.len() == 6 && cases.values().all(|(_, order)| ratios::balanced(order, 10)),
        "expected six complete reversed query schedules"
    );
    Ok(())
}
