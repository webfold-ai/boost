//! Run boost on the ClickBench IsMobile data (binned format from fb_prep), squared-error AND
//! logistic loss side by side — IsMobile is a 0/1 target, so logistic (binomial deviance, what
//! XGBoost/LightGBM/CatBoost default to) is the architecturally correct choice, not squared-error
//! evaluated-as-a-probability (the honest gap this file used to name). Also fits the Song Lloyd
//! codebook on the round-0 gradient to show the mixed-quant read.
use boost::{quant, train_gbm, GbmModel, Loss};
use std::fs::File;
use std::io::Read;
use std::time::Instant;

fn load(p: &str) -> (usize, usize, Vec<u8>, Vec<f64>) {
    let mut b = Vec::new();
    File::open(p).unwrap().read_to_end(&mut b).unwrap();
    let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let f = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let mut o = 8 + 2 * f; // skip nbins
    let bins = b[o..o + n * f].to_vec();
    o += n * f;
    let y: Vec<f64> = b[o..o + n].iter().map(|&v| f64::from(v)).collect();
    (n, f, bins, y)
}

fn main() {
    let base = std::env::args().nth(1).unwrap_or_else(|| "fine".into());
    // Directory holding fb_train_<base>.bin and fb_test_<base>.bin; CLICKBENCH_DIR, default the current directory.
    let dir = std::env::var("CLICKBENCH_DIR").unwrap_or_else(|_| ".".into());
    let tr = format!("{dir}/fb_train_{base}.bin");
    let te = format!("{dir}/fb_test_{base}.bin");
    let (n, f, bins, y) = load(&tr);
    let (ne, _, binse, ye) = load(&te);
    // column-major bins for train_gbm
    let mut cols: Vec<Vec<u32>> = vec![vec![0u32; n]; f];
    for r in 0..n {
        for j in 0..f {
            cols[j][r] = u32::from(bins[r * f + j]);
        }
    }
    // Song mixed-quant read on the round-0 gradient (pred = mean, grad = pred - y)
    let base_score = y.iter().sum::<f64>() / n as f64;
    let g0: Vec<f64> = y.iter().map(|&yi| base_score - yi).collect();
    for &k in &[3usize, 16, 256] {
        let cb = quant::fit(&g0, k, 8, 127);
        println!("  Lloyd codebook K={k}: scale {:.4}, levels[0..3]={:?}", cb.scale, &cb.levels[..k.min(3)]);
    }

    let eval = |model: &GbmModel, name: &str, el: f64| {
        let mut ll = 0.0f64;
        let mut correct = 0usize;
        for r in 0..ne {
            let rb: Vec<u32> = (0..f).map(|j| u32::from(binse[r * f + j])).collect();
            let p = model.predict_proba_row(&rb).clamp(1e-7, 1.0 - 1e-7);
            ll += -(ye[r] * p.ln() + (1.0 - ye[r]) * (1.0 - p).ln());
            if (p >= 0.5) == (ye[r] > 0.5) {
                correct += 1;
            }
        }
        println!(
            "boost ({name}, 100 trees d6): train {:.2}s  test logloss {:.4}  acc {:.4}",
            el,
            ll / ne as f64,
            correct as f64 / ne as f64
        );
    };

    let t = Instant::now();
    let model_sq = train_gbm(&cols, &y, 256, 1.0, 0.0, 6, 1, 100, 0.3, Loss::Squared);
    eval(&model_sq, "squared-error", t.elapsed().as_secs_f64());

    let t = Instant::now();
    let model_lg = train_gbm(&cols, &y, 256, 1.0, 0.0, 6, 1, 100, 0.3, Loss::Logistic);
    eval(&model_lg, "logistic", t.elapsed().as_secs_f64());
}
