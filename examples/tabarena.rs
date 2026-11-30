use boost::{train_gbm, fit_quantile_edges, apply_quantile_edges, Loss};
use std::io::Write;
fn read_csv(path: &str) -> (Vec<f64>, Vec<Vec<f64>>) {
    let s = std::fs::read_to_string(path).unwrap();
    let rows: Vec<Vec<f64>> = s.lines().filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|x| x.trim().parse::<f64>().unwrap_or(f64::NAN)).collect()).collect();
    let d = rows[0].len() - 1;
    let y: Vec<f64> = rows.iter().map(|r| r[0]).collect();
    let mut cols = vec![vec![0f64; rows.len()]; d];
    for (i, r) in rows.iter().enumerate() { for c in 0..d { cols[c][i] = r[c + 1]; } }
    (y, cols)
}
fn main() {
    let name = std::env::args().nth(1).unwrap();
    let dir = format!("{}/projects/boostfold-wt/tabarena", std::env::var("HOME").unwrap());
    let (ytr, tr) = read_csv(&format!("{}/{}.train.csv", dir, name));
    let (yte, te) = read_csv(&format!("{}/{}.test.csv", dir, name));
    let (nb, d) = (256u32, tr.len());
    let (mut trb, mut teb) = (vec![], vec![]);
    for c in 0..d {
        let e = fit_quantile_edges(&tr[c], nb);
        trb.push(apply_quantile_edges(&tr[c], &e));
        teb.push(apply_quantile_edges(&te[c], &e));
    }
    let t0 = std::time::Instant::now();
    let m = train_gbm(&trb, &ytr, nb, 1.0, 0.0, 6, 20, 300, 0.1, Loss::Logistic);
    let dt = t0.elapsed().as_secs_f64();
    let mut out = String::new();
    for i in 0..yte.len() {
        let row: Vec<u32> = (0..d).map(|c| teb[c][i]).collect();
        out.push_str(&format!("{}\n", m.predict_proba_row(&row)));
    }
    std::fs::File::create(format!("{}/{}.boost.probs", dir, name)).unwrap().write_all(out.as_bytes()).unwrap();
    eprintln!("{}: {} trees, train {:.2}s", name, m.trees.len(), dt);
}
