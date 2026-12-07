//! The model plan on a real arena task. Reads the `.bin` export `examples/arena.rs` reads (the
//! same format, the same loader; the datasets are NOT part of this repository — running this
//! needs the exported arena files, and a missing file is skipped with a note, not a panic).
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

fn read_f64(buf: &[u8], off: &mut usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = *off + i * 8;
        out.push(f64::from_le_bytes(buf[s..s + 8].try_into().unwrap()));
    }
    *off += n * 8;
    out
}

/// The train half of the `.bin` format — `u32` feature count, `u32` train-row count, the train
/// features row-major, the train targets. (The format then carries the test half; this example
/// carves its validation out of the train rows, so the test half is never read.)
struct Dataset {
    xtr: Vec<Vec<f64>>, // column-major: xtr[j][row]
    ytr: Vec<f64>,
}

fn load(buf: &[u8]) -> Dataset {
    let f = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let mut off = 12;
    let xtr_flat = read_f64(buf, &mut off, ntr * f); // row-major, as written by export_arena.py
    let ytr = read_f64(buf, &mut off, ntr);
    let xtr = (0..f)
        .map(|j| (0..ntr).map(|r| xtr_flat[r * f + j]).collect())
        .collect();
    Dataset { xtr, ytr }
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
                eprintln!("skipping {nm}: cannot read {path}: {e}");
                continue;
            }
        };
        if buf.len() < 12 {
            eprintln!("skipping {nm}: {path} is shorter than the 12-byte header");
            continue;
        }
        let d = load(&buf);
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
