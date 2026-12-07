//! The model plan on a real arena task. Reads the `.bin` export `examples/arena.rs` reads (the
//! same format; the datasets are NOT part of this repository — running this needs the exported
//! arena files, and a file that is missing or truncated makes the example print which file and
//! what is missing and exit with a nonzero code).
//! The example's own validation set is carved out of the train rows with
//! [`boost::validation_split`] (the format's separate test half is not needed here), both sides
//! binned against train-fit edges exactly as `examples/arena.rs` does. Binary tasks train
//! `Loss::Logistic`; multiclass files are skipped with a note — this example demonstrates the
//! plan layer, not a new multiclass path.
//!
//! Printed per dataset: the suggested plan ([`boost::Plan::suggest`]), the validation split
//! sizes, the early-stopped run, the search report over a small space, and the top-ten
//! split-count importance shares.

use boost::plan::{
    Plan, SearchSpace, search, split_count_importance, split_count_importance_share,
    train_with_early_stopping, validation_split,
};
use boost::{Loss, apply_quantile_edges, fit_quantile_edges};
use std::fs;

/// Read `n` little-endian `f64`s at `*off`, advancing `*off` past them. The region is
/// bounds-checked before any `buf[s..s + 8]` slice: a file that ends inside it is a short-file
/// error naming the file and the missing bytes, never a panic.
fn read_f64(
    buf: &[u8],
    off: &mut usize,
    n: usize,
    path: &str,
    what: &str,
) -> Result<Vec<f64>, String> {
    let need_bytes = n.checked_mul(8).ok_or_else(|| unsizable(path, what))?;
    let end = (*off)
        .checked_add(need_bytes)
        .ok_or_else(|| unsizable(path, what))?;
    if end > buf.len() {
        return Err(format!(
            "{path} ends inside {what}: needs bytes {}..{} but the file is only {} bytes",
            *off,
            end,
            buf.len()
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = *off + i * 8;
        out.push(f64::from_le_bytes(buf[s..s + 8].try_into().unwrap()));
    }
    *off = end;
    Ok(out)
}

/// The error text for a region whose byte count cannot even be sized (`usize` overflow from a
/// hostile header) — no real file hits it, but it is an `Err`, never a panic.
fn unsizable(path: &str, what: &str) -> String {
    format!("{path} ends inside {what}: the region is too large to size")
}

/// The train half of the `.bin` format. The 12-byte header is three `u32`s — feature count,
/// train-row count, test-row count (`examples/arena.rs:38-41`) — and the body starts at byte
/// 12: the train features row-major, then the train targets. (The format then carries the
/// test half; this example carves its validation out of the train rows, so the test half is
/// never read.)
#[derive(Debug)]
struct Dataset {
    xtr: Vec<Vec<f64>>, // column-major: xtr[j][row]
    ytr: Vec<f64>,
}

/// Parse one `.bin` buffer; `path` rides along only for the error texts. A buffer shorter
/// than the 12-byte header, or one that ends inside the features or the targets, is an `Err`
/// naming the file and the missing bytes — never a panic.
fn load(path: &str, buf: &[u8]) -> Result<Dataset, String> {
    if buf.len() < 12 {
        return Err(format!(
            "{path} is {} bytes, shorter than the 12-byte header (u32 feature count, u32 train-row count, u32 test-row count)",
            buf.len()
        ));
    }
    let f = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let mut off = 12;
    // xtr_flat is row-major, as written by export_arena.py.
    let xtr_flat = read_f64(buf, &mut off, ntr * f, path, "the train features")?;
    let ytr = read_f64(buf, &mut off, ntr, path, "the train targets")?;
    let xtr = (0..f)
        .map(|j| (0..ntr).map(|r| xtr_flat[r * f + j]).collect())
        .collect();
    Ok(Dataset { xtr, ytr })
}

const SPLIT_SEED: u64 = 0;
const SEARCH_SEED: u64 = 1;
const HOLDOUT: f64 = 0.2;
const PATIENCE: u32 = 2;

/// The whole plan pipeline on one binary dataset: suggest, split, early-stop, search, rank.
fn run_plan(name: &str, d: &Dataset) {
    let plan = Plan::suggest(Loss::Logistic);
    println!("{name}: suggested plan {plan:?}");

    let (train_idx, valid_idx) =
        validation_split(d.ytr.len(), HOLDOUT, SPLIT_SEED).expect("holdout is a valid fraction");
    println!(
        "{name}: rows {} -> train {} / validation {}",
        d.ytr.len(),
        train_idx.len(),
        valid_idx.len()
    );

    // Gather the split's rows per column, then bin both sides against TRAIN-fit edges.
    let gather = |idx: &[u32]| -> (Vec<Vec<f64>>, Vec<f64>) {
        let cols = d
            .xtr
            .iter()
            .map(|col| idx.iter().map(|&r| col[r as usize]).collect())
            .collect();
        let y = idx.iter().map(|&r| d.ytr[r as usize]).collect();
        (cols, y)
    };
    let (train_cols, y_train) = gather(&train_idx);
    let (valid_cols, y_valid) = gather(&valid_idx);
    let edges: Vec<Vec<f64>> = train_cols
        .iter()
        .map(|col| fit_quantile_edges(col, plan.n_bins))
        .collect();
    let bin_against = |cols: &[Vec<f64>]| -> Vec<Vec<u32>> {
        cols.iter()
            .zip(&edges)
            .map(|(col, e)| apply_quantile_edges(col, e))
            .collect()
    };
    let train_bins = bin_against(&train_cols);
    let valid_bins = bin_against(&valid_cols);

    let stop = train_with_early_stopping(
        &train_bins,
        &y_train,
        &plan,
        Loss::Logistic,
        (&valid_bins, &y_valid),
        PATIENCE,
    )
    .expect("shapes checked above");
    println!(
        "{name}: early stop — best_round {} of {} rounds, best log-loss {:.4}",
        stop.best_round, stop.rounds_run, stop.best_score
    );

    let space = SearchSpace {
        max_depth: vec![3, 6],
        learning_rate: vec![0.05, 0.1, 0.3],
        lambda: vec![1.0],
        n_rounds: vec![100, 300],
    };
    let report = search(
        &train_bins,
        &y_train,
        &plan,
        &space,
        Loss::Logistic,
        (&valid_bins, &y_valid),
        SEARCH_SEED,
    )
    .expect("shapes checked above");
    println!(
        "{name}: searched {} trials; best (depth {}, lr {}, lambda {}, rounds {}) score {:.4}",
        report.trials.len(),
        report.best.0.max_depth,
        report.best.0.learning_rate,
        report.best.0.lambda,
        report.best.0.n_rounds,
        report.best.1
    );
    for (trial, score) in &report.trials {
        println!(
            "{name}:   depth {:2} lr {:.2} lambda {:4.1} rounds {:3} -> {:.4}",
            trial.max_depth, trial.learning_rate, trial.lambda, trial.n_rounds, score
        );
    }

    let share = split_count_importance_share(&stop.model);
    let counts = split_count_importance(&stop.model);
    let mut ranked: Vec<(usize, f64)> = share.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("{name}: top-ten split-count importance share (of the early-stopped model):");
    for &(feature, s) in ranked.iter().take(10) {
        println!(
            "{name}:   feature {feature:3} share {:.4} ({} splits)",
            s, counts[feature]
        );
    }
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("ARENA_DATA_DIR").ok())
        .unwrap_or_else(|| {
            eprintln!("usage: pass the arena data directory as argument 1, or set ARENA_DATA_DIR");
            std::process::exit(2);
        });
    let names = [
        "breast_cancer",
        "wine",
        "iris",
        "credit-g",
        "diabetes",
        "blood-transf",
        "phoneme",
    ];
    for nm in names {
        let path = format!("{dir}/{nm}.bin");
        let buf = match fs::read(&path) {
            Ok(buf) => buf,
            Err(e) => {
                eprintln!("cannot read {path}: {e}");
                std::process::exit(1);
            }
        };
        let d = match load(&path, &buf) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        };
        let n_classes = {
            let mut classes: Vec<i64> = d.ytr.iter().map(|&y| y.round() as i64).collect();
            classes.sort_unstable();
            classes.dedup();
            classes.len()
        };
        if n_classes != 2 {
            println!("{nm}: {n_classes} classes — skipped, this example runs binary tasks only");
            continue;
        }
        run_plan(nm, &d);
    }
    println!("ALLDONE");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes of one whole `.bin` file: 1 feature, 2 train rows, 0 test rows, then the train
    /// features row-major and the train targets.
    fn whole_file() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for v in [1.0f64, 2.0, 0.0, 1.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_whole_file_loads() {
        let d = load("whole.bin", &whole_file()).expect("header plus body");
        assert_eq!(d.xtr, vec![vec![1.0, 2.0]], "column-major: xtr[j][row]");
        assert_eq!(d.ytr, vec![0.0, 1.0]);
    }

    #[test]
    fn a_header_without_a_body_is_an_error_naming_the_file() {
        let header: Vec<u8> = whole_file()[..12].to_vec();
        let err = load("header-only.bin", &header).expect_err("no body after the header");
        assert!(
            err.contains("header-only.bin") && err.contains("train features"),
            "error must name the file and the missing region: {err}"
        );
    }

    #[test]
    fn a_file_cut_inside_a_column_is_an_error_naming_the_file() {
        // 12 header bytes, one full f64, then 4 bytes of the next: the train-features region
        // (bytes 12..28) is cut in the middle.
        let cut: Vec<u8> = whole_file()[..12 + 8 + 4].to_vec();
        let err = load("cut.bin", &cut).expect_err("the buffer ends inside a column");
        assert!(
            err.contains("cut.bin") && err.contains("train features"),
            "error must name the file and the missing region: {err}"
        );
    }
}
