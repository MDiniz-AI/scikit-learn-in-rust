//! Reconstruct the five engines' expected buffers without a model or wheel.
//! Sum class documents as integers and delay division until the very end.
use super::super::fingerprint::{append_compressed, hex};
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

const CLASSES: usize = 8;
const TRAIN: usize = 4096;
const QUERY: usize = 512;
const PER_CLASS: i64 = (TRAIN / CLASSES) as i64;
const LABELS: [i64; CLASSES] = [7, 44, 81, 118, 155, 192, 229, 266];

pub(super) struct Fixture {
    pub width: usize,
    pub source: String,
    pub nnz: [usize; 2],
    pub decisions: String,
    pub exact: String,
    pub previous: String,
    pub error: f64,
    pub sparse_bytes: usize,
    pub dense_bytes: usize,
}

// The two widths are fixed by the study, never supplied by the report.
pub(super) static FIXTURES: LazyLock<[Result<Fixture>; 2]> =
    LazyLock::new(|| [128, 2048].map(rebuild));

type Row = Vec<(usize, i64)>;

fn documents(width: usize) -> Vec<Row> {
    let span = (width - 16) / 4;
    let mut rows = Vec::with_capacity(TRAIN + QUERY);
    for group in 0..(TRAIN + QUERY) / CLASSES {
        for position in 0..CLASSES {
            if group >= TRAIN / CLASSES && group % 2 == 1 && position == CLASSES - 1 {
                rows.push(Vec::new());
                continue;
            }
            let topic = (group + 3 * position) % CLASSES;
            let mut row = vec![(topic, 2 + (group % 2) as i64), (8 + group % 8, 2)];
            for (block, count) in [1, 2, 1, 2].into_iter().enumerate() {
                row.push((16 + block * span + (group + block) % span, count));
            }
            rows.push(row);
        }
    }
    rows
}

fn integers(hash: &mut Sha256, values: &[i64]) {
    hash.update(format!("<i8:({},):", values.len()));
    for v in values {
        hash.update(v.to_le_bytes());
    }
}

fn centers(width: usize, values: &[f64]) -> String {
    let mut hash = Sha256::new();
    hash.update(format!("<f8:({CLASSES}, {width}):"));
    for v in values {
        hash.update(v.to_le_bytes());
    }
    hex(hash)
}

fn decisions(sums: &[i64], width: usize, queries: &[Row]) -> Result<String> {
    let norms: Vec<i64> = sums
        .chunks_exact(width)
        .map(|row| row.iter().map(|v| v * v).sum())
        .collect();
    let mut labels = Vec::with_capacity(QUERY);
    let mut ties = 0;
    for query in queries {
        // Multiply squared distances by 512² and drop the common query
        // norm. A negative score is valid. Keep the first minimum.
        let scores: [i64; CLASSES] = std::array::from_fn(|c| {
            let dot: i64 = query.iter().map(|&(j, v)| sums[c * width + j] * v).sum();
            norms[c] - 2 * PER_CLASS * dot
        });
        let winner = (0..CLASSES).min_by_key(|&c| scores[c]).unwrap();
        let equal = scores.iter().filter(|&&v| v == scores[winner]).count();
        ensure!(
            equal == if query.is_empty() { CLASSES } else { 1 },
            "unexpected class tie"
        );
        ties += usize::from(equal > 1);
        labels.push(LABELS[winner]);
    }
    ensure!(ties == 32, "wrong number of blank documents");
    let mut hash = Sha256::new();
    integers(&mut hash, &LABELS);
    integers(&mut hash, &labels);
    Ok(hex(hash))
}

fn rebuild(width: usize) -> Result<Fixture> {
    let rows = documents(width);
    let (train, query) = rows.split_at(TRAIN);
    let mut counts = [0_i64; CLASSES];
    let mut sums = vec![0_i64; CLASSES * width];
    let mut running = vec![0.; sums.len()];
    let mut targets = Vec::with_capacity(TRAIN);
    let mut dense = vec![0.; width];
    for row in train {
        let class = row[0].0;
        targets.push(LABELS[class]);
        counts[class] += 1;
        dense.fill(0.);
        let offset = class * width;
        for &(j, v) in row {
            sums[offset + j] += v;
            dense[j] = v as f64;
        }
        // Reproduce the *previous* dense running mean, including every
        // zero. Its rounding difference is part of the evidence.
        for (mean, v) in running[offset..offset + width].iter_mut().zip(&dense) {
            *mean += (v - *mean) / counts[class] as f64;
        }
    }
    ensure!(counts == [PER_CLASS; CLASSES], "class count mismatch");
    let exact: Vec<_> = sums.iter().map(|&v| v as f64 / PER_CLASS as f64).collect();
    let error = exact
        .iter()
        .zip(&running)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max);
    ensure!(
        error > 0. && error <= 1e-12,
        "lost the running-mean control"
    );

    let mut hash = Sha256::new();
    let csr = |hash: &mut Sha256, rows: &[Row]| {
        append_compressed(
            hash,
            rows.iter()
                .map(|row| row.iter().map(|&(j, v)| (j, v as f64))),
            false,
        )
    };
    let mut sparse_bytes = csr(&mut hash, train);
    integers(&mut hash, &targets);
    sparse_bytes += TRAIN * 8 + csr(&mut hash, query);
    Ok(Fixture {
        width,
        source: hex(hash),
        nnz: [train, query].map(|rows| rows.iter().map(Row::len).sum()),
        decisions: decisions(&sums, width, query)?,
        exact: centers(width, &exact),
        previous: centers(width, &running),
        error,
        sparse_bytes,
        dense_bytes: 8 * (TRAIN + (TRAIN + QUERY) * width),
    })
}
