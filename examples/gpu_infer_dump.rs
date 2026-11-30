//! Train a model, flatten it, dump the CUDA kernel's inputs plus the CPU reference predictions —
//! the fixture the `.cu` forward-pass kernel is checked against for an exact match, the same
//! MATCH-gate discipline `song`'s GPU work already runs (Lean oracle vs. real hardware).

use boost::{train_gbm, FlatEnsemble, Loss, MISSING_BIN};
use std::fs;
use std::io::Write;
use std::path::Path;

fn write_i32(path: &Path, data: &[i32]) {
    let mut f = fs::File::create(path).unwrap();
    for &v in data {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn write_u32(path: &Path, data: &[u32]) {
    let mut f = fs::File::create(path).unwrap();
    for &v in data {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn write_bool_as_u8(path: &Path, data: &[bool]) {
    let mut f = fs::File::create(path).unwrap();
    let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
    f.write_all(&bytes).unwrap();
}

fn write_f64(path: &Path, data: &[f64]) {
    let mut f = fs::File::create(path).unwrap();
    for &v in data {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn main() {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let out_dir = Path::new(&out_dir);
    fs::create_dir_all(out_dir).unwrap();

    // A synthetic dataset with real per-feature signal, large enough to exercise real tree depth
    // and enough rows that a GPU-vs-CPU mismatch would show up, small enough to build instantly.
    let n_rows: usize = 20_000;
    let n_features: usize = 16;
    let n_bins: u32 = 32;

    // Deterministic pseudo-random generator (splitmix64) — no external RNG crate, reproducible.
    fn splitmix64(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    let mut seed: u64 = 42;
    // Feature 0 carries real MISSING_BIN entries (~5% of rows) so this fixture actually EXERCISES
    // the learned default-direction routing on the GPU kernels, not just plumbs it unexercised —
    // the gap the gpu/README named ("neither kernel reads missing_left... doesn't corrupt the
    // existing fixture... but the kernels are not correct... until updated").
    let feature_bins: Vec<Vec<u32>> = (0..n_features)
        .map(|f| {
            (0..n_rows)
                .map(|_| {
                    if f == 0 && splitmix64(&mut seed) % 20 == 0 {
                        MISSING_BIN
                    } else {
                        (splitmix64(&mut seed) % n_bins as u64) as u32
                    }
                })
                .collect()
        })
        .collect();

    // y depends on features 0..3's bins nonlinearly, plus noise from the rest — real signal, not
    // a degenerate all-one-feature case.
    let y: Vec<f64> = (0..n_rows)
        .map(|r| {
            // A missing feature 0 contributes its column's mean bin instead of the sentinel
            // value itself (u32::MAX as f64 would corrupt the signal) — a plausible real-world
            // "impute with the mean, but still route by the learned direction at train time".
            let f0 = if feature_bins[0][r] == MISSING_BIN { n_bins as f64 / 2.0 } else { feature_bins[0][r] as f64 };
            let f1 = feature_bins[1][r] as f64;
            let f2 = feature_bins[2][r] as f64;
            let noise = ((splitmix64(&mut seed) % 1000) as f64 / 1000.0) - 0.5;
            f0 * 2.0 + (f1 * f1) * 0.1 - f2 * 1.5 + noise
        })
        .collect();

    let n_missing = feature_bins[0].iter().filter(|&&b| b == MISSING_BIN).count();
    println!("feature 0: {n_missing}/{n_rows} rows are MISSING_BIN (exercises the default-direction routing)");

    let model = train_gbm(&feature_bins, &y, n_bins, 1.0, 0.0, 6, 20, 30, 0.3, Loss::Squared);
    println!("trained {} trees", model.trees.len());

    let ensemble: FlatEnsemble = model.flatten();
    let n_nodes = ensemble.feature.len();
    println!("flattened: {n_nodes} total nodes across {} trees", ensemble.tree_offset.len());

    // Row-major bin buffer: row * n_features + feature.
    let mut row_bins_flat = vec![0u32; n_rows * n_features];
    for r in 0..n_rows {
        for f in 0..n_features {
            row_bins_flat[r * n_features + f] = feature_bins[f][r];
        }
    }

    let cpu_preds: Vec<f64> = (0..n_rows)
        .map(|r| {
            let row_bins: Vec<u32> = (0..n_features).map(|f| row_bins_flat[r * n_features + f]).collect();
            ensemble.predict_row(&row_bins)
        })
        .collect();

    write_i32(&out_dir.join("feature.bin"), &ensemble.feature);
    write_i32(&out_dir.join("bin.bin"), &ensemble.bin);
    write_bool_as_u8(&out_dir.join("missing_left.bin"), &ensemble.missing_left);
    write_i32(&out_dir.join("left.bin"), &ensemble.left);
    write_i32(&out_dir.join("right.bin"), &ensemble.right);
    write_f64(&out_dir.join("value.bin"), &ensemble.value);
    write_i32(&out_dir.join("tree_offset.bin"), &ensemble.tree_offset);
    write_u32(&out_dir.join("row_bins.bin"), &row_bins_flat);
    write_f64(&out_dir.join("cpu_preds.bin"), &cpu_preds);

    let meta = format!(
        "{n_rows} {n_features} {n_nodes} {} {} {}\n",
        ensemble.tree_offset.len(),
        ensemble.learning_rate,
        ensemble.base_score
    );
    fs::write(out_dir.join("meta.txt"), meta).unwrap();

    println!("wrote fixture to {}", out_dir.display());
}
