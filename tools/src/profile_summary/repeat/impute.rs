//! The six-layout study has two fixed launch logs. Compare all the way
//! back to those logs: even a consistent change in both builds is a
//! different experiment. Rebuilds may change the executables and host.
use super::{check_rate, digest, ratios, side};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{collections::BTreeMap, fs};

fn original(seed: u64) -> Result<Value> {
    let hash = match seed {
        460 => "9c80c335d198b4e01fe38d7171c2546a9165a156155028e5fcdcfc1ba2940a77",
        457 => "45296bb2a611a62666e41605b55528de82f5174b84811f085eb186d764d46930",
        _ => anyhow::bail!("expected order seed 460 or 457"),
    };
    let path = crate::root()?.join(format!("docs/profiles/impute-csr-macos-{seed}.json"));
    let bytes = fs::read(path)?;
    ensure!(digest(&bytes) == hash, "changed six-layout archive");
    Ok(serde_json::from_slice(&bytes)?)
}

pub(super) fn same_answers(a: &Value, b: &Value) -> bool {
    [
        "runner_sources_sha256",
        "input_sha256",
        "statistics_sha256",
        "output_sha256",
        "first_mean",
        "max_abs_error",
    ]
    .iter()
    .all(|key| a[key] == b[key])
}

pub(super) fn schedule(report: &Value) -> Result<()> {
    let host = if let Some(repeat) = report.get("repeat") {
        ensure!(report.get("host").is_none(), "ambiguous control host");
        &repeat["source_host"]
    } else {
        &report["host"]
    };
    ensure!(
        report["threads"] == 1
            && report["rows"] == 32768
            && report.get("zero").is_none()
            && report.get("artifact").is_none()
            && host.as_str().is_some_and(|h| h.ends_with(" · release")),
        "expected a single-threaded release imputation study"
    );
    let seed = report["order_seed"]
        .as_u64()
        .context("missing order seed")?;
    let archive = original(seed)?;
    let expected = archive["runs"]
        .as_array()
        .context("missing archived runs")?;
    let runs = report["runs"].as_array().context("missing runs")?;
    ensure!(runs.len() == expected.len(), "wrong worker count");
    let mut orders = BTreeMap::<_, Vec<_>>::new();
    for (i, (row, pinned)) in runs.iter().zip(expected).enumerate() {
        let result = &row["result"];
        ensure!(
            row["round"] == pinned["round"]
                && row["build"] == pinned["build"]
                && row["job"] == pinned["job"]
                && same_answers(result, &pinned["result"])
                && result.as_object().is_some_and(|fields| fields.len() == 8),
            "launch, fixture or numerical evidence differs at worker {}",
            i + 1
        );
        let layout = row["job"]["layout"].as_str().context("missing layout")?;
        let round = row["round"].as_u64().context("missing round")?;
        orders.entry(layout).or_default().push((round, side(row)?));
        for name in ["fit", "transform"] {
            let phase = &result[name];
            ensure!(
                phase.as_object().is_some_and(|fields| fields.len() == 6)
                    && phase["trials_ms"].as_array().is_some_and(|v| v.len() == 7),
                "missing {name} measurements at worker {}",
                i + 1
            );
            check_rate(phase, 32768)?;
        }
    }
    ensure!(
        orders.len() == 6
            && orders
                .values()
                .all(|v| ratios::balanced(v, runs.len() / 12)),
        "expected reversed launch pairs in every layout"
    );
    Ok(())
}

// Assess one runner and seed at a time. A loss must clear the full
// control spread, even when all three rounded endpoints look identical.
pub(super) fn assessment(times: &[Vec<f64>; 3]) -> String {
    let [ab, aa, bb] = times.each_ref().map(|pairs| ratios::interval(pairs));
    let result = if ab.1 < 1. && ab.1 < aa.0 && ab.1 < bb.0 {
        "yes"
    } else {
        "no"
    };
    format!(
        "\nRow-major fit: A/B upper {:.6}, A/A and B/B lower {:.6} and {:.6}. \
         Below 1 and both controls on this schedule: **{result}**.\n",
        ab.1, aa.0, bb.0
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn both_schedules_pin_the_shuffled_jobs_and_answers_even_for_rebuilds() -> Result<()> {
        let mut report = original(460)?;
        report["builds"][0]["sha256"] = json!("a".repeat(64));
        schedule(&report)?;
        schedule(&original(457)?)?;
        let runs = report["runs"].as_array_mut().unwrap();
        // Swap complete adjacent pairs, preserving all slot reversals.
        runs.swap(0, 2);
        runs.swap(1, 3);
        assert!(schedule(&report).is_err());
        let mut report = original(457)?;
        for row in report["runs"].as_array_mut().unwrap() {
            row["result"]["output_sha256"] = json!("f".repeat(64));
        }
        assert!(schedule(&report).is_err());
        Ok(())
    }

    #[test]
    fn a_loss_must_clear_both_controls_without_rounding() {
        let check = |ab, aa, bb| assessment(&[vec![ab; 10], vec![aa; 10], vec![bb; 10]]);
        assert!(check(0.99999999, 1., 1.).contains("**yes**"));
        assert!(check(1., 1.01, 1.01).contains("**no**"));
        assert!(check(0.99, 0.99, 1.).contains("**no**"));
        assert!(check(0.99, 1., 0.98).contains("**no**"));
    }
}
