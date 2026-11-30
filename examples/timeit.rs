use boost::{train_gbm, Loss};
use std::time::Instant;
fn main() {
    let (n, f, nb) = (400_000usize, 50usize, 64u32);
    let mut s: u64 = 88172645463325252;
    let mut rng = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut cols: Vec<Vec<u32>> = vec![vec![0u32; n]; f];
    let mut y = vec![0f64; n];
    for r in 0..n {
        let mut t = 0.0;
        for c in 0..f {
            let b = (rng() % nb as u64) as u32; cols[c][r] = b;
            if c < 6 { t += b as f64 * (c as f64 + 1.0); }
        }
        y[r] = t + ((rng() % 1000) as f64) / 500.0;
    }
    let t0 = Instant::now();
    let m = train_gbm(&cols, &y, nb, 1.0, 0.0, 6, 20, 40, 0.1, Loss::Squared);
    let dt = t0.elapsed();
    let mut se = 0.0;
    for r in 0..n {
        let row: Vec<u32> = (0..f).map(|c| cols[c][r]).collect();
        se += (m.predict_row(&row) - y[r]).powi(2);
    }
    println!("TRAIN {:.2}s  RMSE {:.6}  trees {}", dt.as_secs_f64(), (se / n as f64).sqrt(), m.trees.len());
}
