//! boost on the small OpenML arena tasks, read from locally exported CSV splits (the export
//! script and the datasets are not part of this repository; nothing is committed).
//! (the splits are the same `train_test_split` output, `random_state=0`, read bit-for-bit).
//! Binary tasks train `Loss::Logistic` directly; multiclass (wine, iris) uses
//! one-vs-rest (K binary `Loss::Logistic` models, argmax of `predict_proba_row`) — boost has
//! no native multiclass loss yet, and one-vs-rest needs no new library primitive: each
//! sub-problem is exactly `train_gbm` + `Loss::Logistic`, run K times.
//!
//! Test rows are binned against TRAIN-fit edges (`fit_quantile_edges`/`apply_quantile_edges`), not
//! re-binned against themselves — the correctness gap `train_gbm_from_raw` alone left for any
//! caller with a genuine held-out set (it bins its own training columns internally and never
//! exposes the edges), closed here at the library level, not hacked around in this example.

use boost::{apply_quantile_edges, bin_dataset_parallel, fit_quantile_edges, train_gbm, Loss};
use std::fs;
use std::time::Instant;

fn read_f64(buf: &[u8], off: &mut usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = *off + i * 8;
        out.push(f64::from_le_bytes(buf[s..s + 8].try_into().unwrap()));
    }
    *off += n * 8;
    out
}

struct Dataset {
    f: usize,
    xtr: Vec<Vec<f64>>, // column-major: xtr[j][row]
    ytr: Vec<f64>,
    xte: Vec<Vec<f64>>,
    yte: Vec<f64>,
}

fn load(path: &str) -> Dataset {
    let buf = fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let f = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let ntr = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
    let nte = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
    let mut off = 12;
    let xtr_flat = read_f64(&buf, &mut off, ntr * f); // row-major, as written by export_arena.py
    let ytr = read_f64(&buf, &mut off, ntr);
    let xte_flat = read_f64(&buf, &mut off, nte * f);
    let yte = read_f64(&buf, &mut off, nte);
    let to_cols = |flat: &[f64], n: usize| -> Vec<Vec<f64>> {
        (0..f).map(|j| (0..n).map(|r| flat[r * f + j]).collect()).collect()
    };
    Dataset { f, xtr: to_cols(&xtr_flat, ntr), ytr, xte: to_cols(&xte_flat, nte), yte }
}

const N_BINS: u32 = 32;

/// Train one binary Loss::Logistic model on `(xtr, ytr01)`, return `predict_proba_row` for every
/// test row — the one building block both the binary and one-vs-rest multiclass paths share.
fn fit_predict_binary(
    xtr: &[Vec<f64>],
    ytr01: &[f64],
    xte: &[Vec<f64>],
    n_rounds: u32,
    max_depth: u32,
    lambda: f64,
    lr: f64,
) -> Vec<f64> {
    let edges: Vec<Vec<f64>> = xtr.iter().map(|col| fit_quantile_edges(col, N_BINS)).collect();
    let train_bins = bin_dataset_parallel(xtr, N_BINS);
    let model = train_gbm(
        &train_bins, ytr01, N_BINS, lambda, 0.0, max_depth, 1, n_rounds, lr, Loss::Logistic,
    );
    let nte = xte[0].len();
    let test_bins: Vec<Vec<u32>> =
        xte.iter().zip(&edges).map(|(col, e)| apply_quantile_edges(col, e)).collect();
    (0..nte)
        .map(|r| {
            let row_bins: Vec<u32> = test_bins.iter().map(|col| col[r]).collect();
            model.predict_proba_row(&row_bins)
        })
        .collect()
}

fn run(name: &str, d: &Dataset, n_rounds: u32, max_depth: u32, lambda: f64, lr: f64) -> (f64, f64) {
    let mut classes: Vec<i64> = d.ytr.iter().map(|&y| y.round() as i64).collect();
    classes.sort_unstable();
    classes.dedup();
    let nte = d.yte.len();
    let t = Instant::now();

    let pred_class: Vec<i64> = if classes.len() == 2 {
        let p = fit_predict_binary(&d.xtr, &d.ytr, &d.xte, n_rounds, max_depth, lambda, lr);
        p.iter().map(|&pi| i64::from(pi >= 0.5)).collect()
    } else {
        // one-vs-rest: one binary model per class, argmax of predict_proba_row across classes.
        let mut proba: Vec<Vec<f64>> = Vec::with_capacity(classes.len()); // proba[k][row]
        for &k in &classes {
            let yk: Vec<f64> = d.ytr.iter().map(|&y| f64::from(y.round() as i64 == k)).collect();
            proba.push(fit_predict_binary(&d.xtr, &yk, &d.xte, n_rounds, max_depth, lambda, lr));
        }
        (0..nte)
            .map(|r| {
                let (mut best_k, mut best_p) = (classes[0], f64::NEG_INFINITY);
                for (ki, &k) in classes.iter().enumerate() {
                    if proba[ki][r] > best_p {
                        best_p = proba[ki][r];
                        best_k = k;
                    }
                }
                best_k
            })
            .collect()
    };

    let el = t.elapsed().as_secs_f64();
    let correct = (0..nte).filter(|&r| pred_class[r] == d.yte[r].round() as i64).count();
    let acc = correct as f64 / nte as f64;
    println!(
        "{name:16} ntr={:4} nte={:4} cls={} f={:3}  boost(logistic) acc {:.4}  ({:.2}s)",
        d.ytr.len(),
        nte,
        classes.len(),
        d.f,
        acc,
        el
    );
    (acc, el)
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("ARENA_DATA_DIR").ok())
        .unwrap_or_else(|| {
            eprintln!("usage: pass the arena data directory as argument 1, or set ARENA_DATA_DIR");
            std::process::exit(2);
        });
    let n_rounds: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(100);
    let max_depth: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let lambda: f64 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let lr: f64 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(0.1);
    println!("rounds={n_rounds} max_depth={max_depth} lambda={lambda} lr={lr}");

    let names = [
        "breast_cancer",
        "wine",
        "iris",
        "credit-g",
        "diabetes",
        "blood-transf",
        "phoneme",
    ];
    let mut accs = Vec::new();
    for nm in names {
        let d = load(&format!("{dir}/{nm}.bin"));
        let (acc, _) = run(nm, &d, n_rounds, max_depth, lambda, lr);
        accs.push(acc);
    }
    println!("\nMEAN boost(logistic) acc {:.4}", accs.iter().sum::<f64>() / accs.len() as f64);
    println!("ALLDONE");
}
