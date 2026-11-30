//! Mixed-precision gradient quantization — the Song δS=0 Lloyd codebook (`Song/BoostKernel` (on song's unmerged branch `clay/song-boost-tabular-integer-grid`, `4dec433`))
//! on boost's histogram. The gradient and Hessian ride a `K`-level, data-fit codebook onto the
//! integer grid, so a feature's per-bin ledger accumulates INTEGERS ([`QLeafStat`]) rather than f64
//! [`crate::LeafStat`]. Two properties fall out, both proved in Song's `Boost.lean`:   CITATION-EXEMPT: `Song/Boost` is on no `song` branch — claim unverified
//!
//! * **Bit-exact parallel reduction.** Integer `+` is EXACTLY associative and commutative
//!   (`hsum_merge_order_free`), so a rayon-parallel histogram lands byte-identical to a serial one,
//!   for any thread/chunk schedule. f64 `+` is non-associative and cannot promise this (measured on
//!   the CUDA trainer: 274/880 f64 buckets differed across thread counts, max Δ 1399). The int grid
//!   is what makes the parallel [`crate::histogram`] deterministic.
//! * **`K`× smaller, and the floor is the codebook not the bit-width.** `K` is the mixed-precision
//!   knob: 3 ternary, 16 int4, 64 int6, 256 int8. The centroid IS `x = B/U` — the cluster sum over
//!   its count (`lloydFit`: SELECT nearest → ACCUMULATE per cluster → `x=B/U`). Measured in Song: a
//!   ternary Lloyd codebook matches an 8-bit UNIFORM grid's histogram accuracy, 1121× better than a
//!   uniform ternary grid — because the levels sit where the gradient mass is, not on an even grid.
//!
//! Design: quantization is a *drop-in* under the existing split-finder. [`quantized_histogram`]
//! builds the int table; [`dense_dequant`] reads it back as f64 [`crate::LeafStat`] bins, so
//! [`crate::best_split`] and the `x=B/U` leaf are reused unchanged — only the accumulate is on ℤ.

use crate::LeafStat;
use apeiron::map::hashtrinity::{Monoid, Regen, Table};

/// A δS=0 Lloyd codebook: `K` data-fit levels, their signed integer codes on the `[-nmax, nmax]`
/// grid, and the dequant scale (`real ≈ code · scale`). The codebook is the whole freedom; `K`
/// picks the precision.
#[derive(Clone, Debug, PartialEq)]
pub struct Codebook {
    /// The `K` centroids (data-fit levels), each an `x = B/U` (cluster mean).
    pub levels: Vec<f64>,
    /// Each level's signed int code on the `[-nmax, nmax]` grid (`round(level / scale)`).
    pub codes: Vec<i32>,
    /// The dequant scale: `real ≈ code · scale`. Zero for an all-zero column.
    pub scale: f64,
}

/// Nearest centroid — the NB select (Song `cbAssign`): index of the closest level to `x`.
/// Public so a caller can use the codebook's LEVEL INDEX itself as a coordinate (e.g. a joint
/// multi-feature hashmap key), not just the dequant code `quantize` rides — the same `cbAssign`,
/// exposed at its natural return type instead of re-derived from `quantize`'s int-grid encoding.
#[inline]
#[must_use]
pub fn assign(x: f64, levels: &[f64]) -> usize {
    let mut bj = 0usize;
    let mut bd = f64::INFINITY;
    for (j, &c) in levels.iter().enumerate() {
        let d = (x - c).abs();
        if d < bd {
            bd = d;
            bj = j;
        }
    }
    bj
}

/// **Fit a `K`-level δS=0 codebook** to `xs` (Song `lloydFit`). Quantile-init on a strided sample
/// (concentrated-gradient-safe, unlike a uniform grid), then iterate the Lloyd step:
/// SELECT nearest (NB) → ACCUMULATE per cluster (B/U) → centroid = `x = B/U` (cluster sum / count),
/// to the fixed point. `nmax` scales the final levels onto the signed integer grid (127 int8,
/// 7 int4, 1 ternary).
#[must_use]
pub fn fit(xs: &[f64], k: usize, iters: usize, nmax: i32) -> Codebook {
    assert!(k >= 1 && !xs.is_empty());
    // strided sample (Song fits on 65536 points; the codebook is a distribution summary)
    let ns = xs.len().min(65_536);
    let stride = (xs.len() / ns).max(1);
    let mut sample: Vec<f64> = (0..ns)
        .map(|i| xs[(i * stride).min(xs.len() - 1)])
        .collect();
    sample.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let m = sample.len();
    // quantile init: the (i+0.5)/K order statistic (levels where the mass is)
    let mut levels: Vec<f64> = (0..k)
        .map(|i| {
            let idx = (((i as f64 + 0.5) / k as f64) * m as f64) as usize;
            sample[idx.min(m - 1)]
        })
        .collect();
    for _ in 0..iters {
        let mut sum = vec![0.0f64; k];
        let mut cnt = vec![0u64; k];
        for &x in &sample {
            let j = assign(x, &levels);
            sum[j] += x; // ACCUMULATE (the B/U numerator/denominator)
            cnt[j] += 1;
        }
        for j in 0..k {
            if cnt[j] > 0 {
                levels[j] = sum[j] / cnt[j] as f64; // centroid = x = B/U
            }
        }
    }
    let absmax = levels.iter().fold(0.0f64, |mx, &v| mx.max(v.abs()));
    let scale = if absmax > 0.0 {
        absmax / f64::from(nmax)
    } else {
        0.0
    };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let codes: Vec<i32> = levels.iter().map(|&v| (v * inv).round() as i32).collect();
    Codebook {
        levels,
        codes,
        scale,
    }
}

/// Quantize each value to its nearest level's integer code (Song `cbQuant` — the NB select onto the
/// grid). The output rides `QLeafStat`'s exact-integer accumulate.
#[must_use]
pub fn quantize(xs: &[f64], cb: &Codebook) -> Vec<i32> {
    xs.iter()
        .map(|&x| cb.codes[assign(x, &cb.levels)])
        .collect()
}

/// The integer gradient/Hessian ledger — a **bit-exact** [`Monoid`]. Integer `+` is exactly
/// associative and commutative, so folding rows in any order / on any thread lands the identical
/// value; the f64 [`crate::LeafStat`] is a commutative monoid only up to rounding. `i64` holds the
/// sum without overflow: `N · nmax ≤ 10^7 · 127 ≈ 1.3·10^9 ≪ i64::MAX`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QLeafStat {
    /// The accumulated quantized gradient `Σ code_g`.
    pub grad: i64,
    /// The accumulated quantized Hessian `Σ code_h`.
    pub hess: i64,
}

impl Monoid for QLeafStat {
    fn identity() -> Self {
        QLeafStat { grad: 0, hess: 0 }
    }
    fn combine(self, other: Self) -> Self {
        QLeafStat {
            grad: self.grad + other.grad,
            hess: self.hess + other.hess,
        }
    }
}
impl std::ops::Add for QLeafStat {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        QLeafStat {
            grad: self.grad + o.grad,
            hess: self.hess + o.hess,
        }
    }
}
/// Exact histogram subtraction — `parent - left = right`, on ℤ, no rounding (the exact analogue of
/// [`crate::LeafStat::sub`], `Collapse.streaming_exact_removal` / `Boost.hist_subtract`).
impl std::ops::Sub for QLeafStat {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        QLeafStat {
            grad: self.grad - o.grad,
            hess: self.hess - o.hess,
        }
    }
}

impl QLeafStat {
    /// Dequantize to the f64 ledger boost's split/leaf consume: `real = code · scale`. The two
    /// scales come from the gradient and Hessian codebooks.
    #[inline]
    #[must_use]
    pub fn dequant(&self, scale_g: f64, scale_h: f64) -> LeafStat {
        LeafStat {
            grad: self.grad as f64 * scale_g,
            hess: self.hess as f64 * scale_h,
        }
    }
}

/// Build a feature's histogram on the INTEGER grid — the mixed-quant analogue of
/// [`crate::histogram`]. `n_bins` sizes the coordinate address space (distinct bin ids, not rows).
/// Bit-exact regardless of accumulation order.
#[must_use]
pub fn quantized_histogram(
    bin_ids: &[u32],
    qgrad: &[i32],
    qhess: &[i32],
    n_bins: u32,
) -> Table<u32, QLeafStat, Regen<u32>> {
    assert_eq!(bin_ids.len(), qgrad.len());
    assert_eq!(bin_ids.len(), qhess.len());
    let mut t: Table<u32, QLeafStat, Regen<u32>> = Table::coordinate_with_capacity(n_bins as usize);
    for i in 0..bin_ids.len() {
        t.accumulate(
            bin_ids[i],
            QLeafStat {
                grad: i64::from(qgrad[i]),
                hess: i64::from(qhess[i]),
            },
        );
    }
    t
}

/// Read the int histogram back as f64 [`crate::LeafStat`] bins (dequantized) — feeds straight into
/// [`crate::best_split`], so the mixed-quant path reuses the exact same split-finder and `x=B/U`
/// leaf. Only the accumulate changed grid.
#[must_use]
pub fn dense_dequant(
    hist: &Table<u32, QLeafStat, Regen<u32>>,
    num_bins: u32,
    scale_g: f64,
    scale_h: f64,
) -> Vec<LeafStat> {
    (0..num_bins)
        .map(|b| {
            hist.get(&b)
                .copied()
                .unwrap_or_default()
                .dequant(scale_g, scale_h)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ternary (K=3) fit recovers the three modes {−, 0, +} where the mass is (data-fit).
    #[test]
    fn ternary_codebook_recovers_modes() {
        let xs = vec![-1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let cb = fit(&xs, 3, 12, 1);
        assert!(cb.levels[0] < -0.5, "left mode: {:?}", cb.levels);
        assert!(cb.levels[1].abs() < 0.01, "zero mode: {:?}", cb.levels);
        assert!(cb.levels[2] > 0.5, "right mode: {:?}", cb.levels);
        assert_eq!(cb.codes, vec![-1, 0, 1], "ternary int codes");
    }

    /// **The int histogram is bit-exact under any partition** — serial == two-chunk merge, to the
    /// bit. This is what f64 `LeafStat` cannot promise (`hsum_merge_order_free`).
    #[test]
    fn quant_histogram_bit_exact_across_partitions() {
        let n = 200_000usize;
        let grad: Vec<f64> = (0..n).map(|i| (i as f64 * 0.0007).sin()).collect();
        let hess: Vec<f64> = (0..n)
            .map(|i| 0.25 * (1.0 - (i % 11) as f64 / 12.0))
            .collect();
        let bins: Vec<u32> = (0..n).map(|i| (i % 64) as u32).collect();
        let cbg = fit(&grad, 16, 8, 127);
        let cbh = fit(&hess, 16, 8, 127);
        let qg = quantize(&grad, &cbg);
        let qh = quantize(&hess, &cbh);
        let serial = quantized_histogram(&bins, &qg, &qh, 64);
        let mid = n / 3; // an uneven split, deliberately
        let h1 = quantized_histogram(&bins[..mid], &qg[..mid], &qh[..mid], 64);
        let h2 = quantized_histogram(&bins[mid..], &qg[mid..], &qh[mid..], 64);
        for b in 0..64u32 {
            let s = serial.get(&b).copied().unwrap_or_default();
            let m = h1
                .get(&b)
                .copied()
                .unwrap_or_default()
                .combine(h2.get(&b).copied().unwrap_or_default());
            assert_eq!(s, m, "bin {b}: int histogram must be order-exact");
        }
    }

    /// The dequantized bucket total tracks the true f64 sum within the quantization error — the
    /// codebook is faithful, so the split it feeds is the same split.
    #[test]
    fn dequant_tracks_true_sum() {
        let n = 100_000usize;
        let grad: Vec<f64> = (0..n).map(|i| (i as f64 * 0.001).cos() * 0.5).collect();
        let cbg = fit(&grad, 32, 8, 127);
        let qg = quantize(&grad, &cbg);
        let true_sum: f64 = grad.iter().sum();
        let q_sum: f64 = qg.iter().map(|&c| c as f64).sum::<f64>() * cbg.scale;
        let rel = (q_sum - true_sum).abs() / true_sum.abs().max(1.0);
        assert!(rel < 0.02, "K=32 codebook sum off by {rel} (>2%)");
    }

    /// Exact subtraction: `parent - left = right` on the int grid, no rounding.
    #[test]
    fn quant_histogram_subtraction_exact() {
        let l = QLeafStat { grad: 37, hess: 12 };
        let r = QLeafStat { grad: -9, hess: 5 };
        let parent = l.combine(r);
        assert_eq!(parent - l, r);
        assert_eq!(parent - r, l);
    }
}
