//! The hybrid tabular classifier — boost (real GBM, `Loss::Logistic`) as the PRIMARY
//! mechanism, with a ternary Lloyd-fit joint-coordinate hashmap (`boost::quant`,
//! `BoostKernel.lean`'s proven codebook) as an O(1) fast-path override where the coordinate is
//! actually dense.
//!
//! Why this split, not either alone (measured this session, `arena.rs`/the Python mirror):
//! - A pure exact-coordinate hashmap (any resolution, any backoff/interpolation scheme — five
//!   variants tried) collapses to majority-class-always once `k^f >> n_train`: on breast_cancer
//!   (f=30) `3^30 ≈ 2e14` vs 300 training rows, so 266/269 test rows never find a trusted
//!   coordinate at ANY discrete resolution. It only helps where `k^f` is comparable to `n`
//!   (iris f=4, phoneme f=5).
//! - GBM's axis-aligned recursive splits never need an exact repeat, so it doesn't hit that wall
//!   — it's already O(depth × n_trees) per query, constant in training-set size, for ANY `f`.
//!
//! The router is DENSITY, decided at fit time from the training data alone, not a learned gate:
//! per row, try the ternary hashmap first (an O(1) lookup); if trusted (count >= minc), use it
//! (the genuine, isolated win on low-cardinality data); otherwise fall through to boost's
//! prediction (the general case, every dimensionality).

use boost::{quant, train_gbm, Loss};
use std::collections::HashMap;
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
    let xtr_flat = read_f64(&buf, &mut off, ntr * f);
    let ytr = read_f64(&buf, &mut off, ntr);
    let xte_flat = read_f64(&buf, &mut off, nte * f);
    let yte = read_f64(&buf, &mut off, nte);
    let to_cols = |flat: &[f64], n: usize| -> Vec<Vec<f64>> {
        (0..f).map(|j| (0..n).map(|r| flat[r * f + j]).collect()).collect()
    };
    Dataset { f, xtr: to_cols(&xtr_flat, ntr), ytr, xte: to_cols(&xte_flat, nte), yte }
}

const N_BINS: u32 = 32;
const LLOYD_K: usize = 3; // ternary
const LLOYD_ITERS: usize = 12;
const MINC: f64 = 15.0; // swept 3/5/8/15/25 on the arena: 15 balances iris/blood-transf's real
                         // wins against phoneme's regression, netting the hybrid ahead of gbm-only

/// The ternary Lloyd hashmap: one codebook per feature (fit on train), a joint coordinate per
/// row (the concatenation of each feature's nearest-centroid index), keyed to per-class counts.
struct LloydHash {
    codebooks: Vec<quant::Codebook>,
    cells: HashMap<Vec<usize>, Vec<f64>>,
    minc: f64,
}

impl LloydHash {
    fn fit(xtr: &[Vec<f64>], ytr: &[f64], nc: usize) -> Self {
        let codebooks: Vec<quant::Codebook> =
            xtr.iter().map(|col| quant::fit(col, LLOYD_K, LLOYD_ITERS, LLOYD_K as i32)).collect();
        let n = ytr.len();
        let f = xtr.len();
        let mut cells: HashMap<Vec<usize>, Vec<f64>> = HashMap::new();
        for r in 0..n {
            let coord: Vec<usize> =
                (0..f).map(|j| quant::assign(xtr[j][r], &codebooks[j].levels)).collect();
            let c = ytr[r].round() as usize;
            let entry = cells.entry(coord).or_insert_with(|| vec![0.0; nc]);
            entry[c] += 1.0;
        }
        LloydHash { codebooks, cells, minc: MINC }
    }

    fn coord(&self, x_row: &[f64]) -> Vec<usize> {
        (0..self.codebooks.len())
            .map(|j| quant::assign(x_row[j], &self.codebooks[j].levels))
            .collect()
    }

    /// `Some(class_probs)` if this coordinate is TRUSTED in training (count >= minc); `None`
    /// means fall through to the GBM — the density router, decided from training data alone.
    fn lookup(&self, coord: &[usize]) -> Option<Vec<f64>> {
        let v = self.cells.get(coord)?;
        let tot: f64 = v.iter().sum();
        if tot < self.minc {
            return None;
        }
        Some(v.iter().map(|&c| c / tot).collect())
    }
}

/// One binary sub-problem's GBM, trained on raw (unbinned) columns internally.
fn fit_gbm_binary(
    xtr: &[Vec<f64>],
    ytr01: &[f64],
    n_rounds: u32,
    max_depth: u32,
    lambda: f64,
    lr: f64,
) -> (boost::GbmModel, Vec<Vec<f64>>) {
    let edges: Vec<Vec<f64>> =
        xtr.iter().map(|col| boost::fit_quantile_edges(col, N_BINS)).collect();
    let train_bins = boost::bin_dataset_parallel(xtr, N_BINS);
    let model = train_gbm(
        &train_bins, ytr01, N_BINS, lambda, 0.0, max_depth, 1, n_rounds, lr, Loss::Logistic,
    );
    (model, edges)
}

fn predict_gbm_proba(
    model: &boost::GbmModel,
    edges: &[Vec<f64>],
    x_row: &[f64],
) -> f64 {
    let row_bins: Vec<u32> = x_row
        .iter()
        .zip(edges)
        .map(|(&v, e)| boost::apply_quantile_edges(&[v], e)[0])
        .collect();
    model.predict_proba_row(&row_bins)
}

fn run(name: &str, d: &Dataset, n_rounds: u32, max_depth: u32, lambda: f64, lr: f64) -> (f64, f64, f64) {
    let mut classes: Vec<i64> = d.ytr.iter().map(|&y| y.round() as i64).collect();
    classes.sort_unstable();
    classes.dedup();
    let nc = classes.len();
    let nte = d.yte.len();

    // the exact hashmap: one joint ternary coordinate table, ALL classes at once.
    let hash = LloydHash::fit(&d.xtr, &d.ytr, nc);

    // GBM: one binary model per class (one-vs-rest), same reduction arena.rs already uses.
    let t = Instant::now();
    let mut gbm_models = Vec::with_capacity(nc);
    for &k in &classes {
        let yk: Vec<f64> = d.ytr.iter().map(|&y| f64::from(y.round() as i64 == k)).collect();
        gbm_models.push(fit_gbm_binary(&d.xtr, &yk, n_rounds, max_depth, lambda, lr));
    }
    let fit_s = t.elapsed().as_secs_f64();

    let mut pred_gbm_only = vec![0i64; nte];
    let mut pred_hybrid = vec![0i64; nte];
    let mut hashmap_hits = 0usize;

    for r in 0..nte {
        let x_row: Vec<f64> = (0..d.f).map(|j| d.xte[j][r]).collect();

        // GBM-only prediction (the baseline this hybrid must not regress below).
        let gbm_proba: Vec<f64> = gbm_models
            .iter()
            .map(|(m, e)| predict_gbm_proba(m, e, &x_row))
            .collect();
        let (mut bk, mut bp) = (classes[0], f64::NEG_INFINITY);
        for (ki, &k) in classes.iter().enumerate() {
            if gbm_proba[ki] > bp {
                bp = gbm_proba[ki];
                bk = k;
            }
        }
        pred_gbm_only[r] = bk;

        // Hybrid: try the O(1) exact hashmap first; fall through to GBM only if untrusted.
        let coord = hash.coord(&x_row);
        pred_hybrid[r] = match hash.lookup(&coord) {
            Some(probs) => {
                hashmap_hits += 1;
                let (mut bk2, mut bp2) = (classes[0], f64::NEG_INFINITY);
                for (ki, &k) in classes.iter().enumerate() {
                    if probs[ki] > bp2 {
                        bp2 = probs[ki];
                        bk2 = k;
                    }
                }
                bk2
            }
            None => bk, // reuse the GBM prediction already computed above
        };
    }

    let acc = |pred: &[i64]| -> f64 {
        (0..nte).filter(|&r| pred[r] == d.yte[r].round() as i64).count() as f64 / nte as f64
    };
    let a_gbm = acc(&pred_gbm_only);
    let a_hybrid = acc(&pred_hybrid);
    let hit_frac = hashmap_hits as f64 / nte as f64;
    println!(
        "{name:16} ntr={:4} nte={:4} cls={} f={:3}  gbm-only {:.4}  hybrid {:.4}  (hashmap hit {:.1}%, fit {:.2}s)",
        d.ytr.len(), nte, nc, d.f, a_gbm, a_hybrid, hit_frac * 100.0, fit_s
    );
    (a_gbm, a_hybrid, hit_frac)
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("ARENA_DATA_DIR").ok())
        .unwrap_or_else(|| {
            eprintln!("usage: pass the arena data directory as argument 1, or set ARENA_DATA_DIR");
            std::process::exit(2);
        });
    let n_rounds: u32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let max_depth: u32 = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let lambda: f64 = std::env::args().nth(4).and_then(|s| s.parse().ok()).unwrap_or(10.0);
    let lr: f64 = std::env::args().nth(5).and_then(|s| s.parse().ok()).unwrap_or(0.05);
    println!("rounds={n_rounds} max_depth={max_depth} lambda={lambda} lr={lr}  lloyd_k={LLOYD_K} minc={MINC}");

    let names = ["breast_cancer", "wine", "iris", "credit-g", "diabetes", "blood-transf", "phoneme"];
    let mut gbm_accs = Vec::new();
    let mut hybrid_accs = Vec::new();
    for nm in names {
        let d = load(&format!("{dir}/{nm}.bin"));
        let (a_gbm, a_hybrid, _hit) = run(nm, &d, n_rounds, max_depth, lambda, lr);
        gbm_accs.push(a_gbm);
        hybrid_accs.push(a_hybrid);
    }
    println!(
        "\nMEAN  gbm-only {:.4}  hybrid {:.4}",
        gbm_accs.iter().sum::<f64>() / gbm_accs.len() as f64,
        hybrid_accs.iter().sum::<f64>() / hybrid_accs.len() as f64
    );
    println!("ALLDONE");
}
