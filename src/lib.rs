//! boost — the gradient-boosting leaf/split primitive as one `x = B/U` fold.
//!
//! Three independently-engineered libraries (XGBoost, LightGBM, CatBoost) each hand-derive the
//! same closed form for a leaf's value: accumulate `(Σgrad, Σhess)` over the leaf's rows, then
//! divide, `-Σgrad/(Σhess+λ)` — a Newton step on the per-leaf loss (measured 2026-07-04, this
//! corpus's clones of all three: XGBoost `src/tree/param.h:239` `CalcWeight`; LightGBM
//! `src/treelearner/feature_histogram.hpp:727` `CalculateSplittedLeafOutput`; CatBoost
//! `private/libs/algo_helpers/online_predictor.{h,cpp}` `SolveNewtonEquation`/`TSum`). That
//! formula is not a tree-specific trick — it is the `d=e=1` weighted-ridge head at the constant
//! feature, proved in Lean as `Substrate.Algebra.Neural.TrainingCollapse.newton_step_lands`, itself the
//! `d=e=1` specialization of the same file's `weightedRidgeHead` (the completed weighted analogue
//! of the file's unweighted `ridgeHead`).
//!
//! This crate is that fold, on the shared [`apeiron`] primitive rather than a hand-rolled
//! `Vec<(f64,f64)>` histogram:
//!
//! * [`LeafStat`] — the `(Σgrad, Σhess)` ledger, a commutative [`Monoid`] under `+`.
//! * [`fold_leaf`] — stream rows into one ledger; order-free (`Web.preduce_schedule_free`).
//! * [`LeafStat::sub`] (`-`) — **exact** stage/subset removal (`stage_removal_exact`, riding
//!   `Collapse.streaming_exact_removal`): LightGBM's "histogram subtraction trick" as a proved
//!   identity, not a heuristic. `total - left = right` for any bin partition.
//! * [`histogram`] — a feature's per-bin ledgers, one `apeiron::map::hashtrinity::Table` accumulate per row
//!   (the counter face, keyed by bin id — an integer is already its own [`apeiron::map::hashtrinity::Coord`],
//!   so the table stores nothing but the ledgers: [`apeiron::map::hashtrinity::Regen`]).
//! * [`best_split`] — the greedy split scan every boosting engine runs, expressed as one
//!   gain-maximizing fold over the cumulative left/right ledgers.
//! * [`grow_tree`] — a full greedy tree, pure recursion on the row partition: no imperative loop
//!   anywhere in the descent, the per-node feature scan itself a max-fold
//!   ([`best_feature_split`], the `Web.preduce` commutative-monoid shape) rather than a scan with
//!   a mutable accumulator.
//! * [`train_gbm`] — the boosting rounds as explicit state-evolution recursion
//!   ([`boost_round`], `SpinorLoop`-shaped: `preds_t = U(preds_{t-1})`), not a `for` loop. Stated
//!   honestly: `U` here is data-adaptive (each round's tree is refit from the accumulated state),
//!   so this recurrence does **not** collapse to `SpinorLoop`'s closed form `B/(1-A)` the way a
//!   fixed-coefficient affine loop would — what transfers is the recursive *shape*, not a closed
//!   form that isn't actually there.
//!
//! Three more per-round closed forms, each grounded in the same 12-op algebra `song/lean/Song/kernel/ISA.lean`
//! proves two renderers for (`Metal.Isa` CPU, `SimtIsa` SPIR-V) — vendored into
//! `apeiron/proof/HashTrinity/Op.lean` (this package has no cross-repo Lake dependency on
//! `song`, so the small self-contained algebra is copied rather than import-coupled, the same
//! choice already made for `Song/Foundation.lean`/`Song/Table.lean`). The split test is `tCmp`;
//! the leaf/statistic accumulate is `aAdd`; `tMax` picks the better of two candidates:
//!
//! * [`LeafStat::value_l1`]/[`LeafStat::gain_l1`] — XGBoost's `ThresholdL1` (L1-regularized leaf
//!   and split gain, `α>0`), proved the global minimizer of `Σgrad·w + (Σhess+λ)/2·w² + α|w|` in
//!   `HashTrinity.BoostOps.leafL1_minimizes` — not previously in this corpus, closed rather than
//!   assumed from `TrainingCollapse`'s own citation of XGBoost's formula. **Wired into
//!   [`grow_tree`]** — every leaf and every split gain now go through `value_l1`/`gain_l1`;
//!   `α=0.0` is the pure-L2 case exactly (`value_l1`'s own identity with [`LeafStat::value`]).
//! * [`categorical_target_stat`]/[`remap_categorical_bins`] — CatBoost's ordered target
//!   statistic, `(Σy+prior·a)/(count+a)`, proved the global minimizer of the shrinkage objective
//!   in `HashTrinity.BoostOps.catTargetStat_minimizes`: the same accumulate-then-divide shape as
//!   [`LeafStat::value`], at a different ledger. `remap_categorical_bins` relabels a categorical
//!   feature's bins by rank, so [`grow_tree`]'s existing ordinal machinery finds the split with no
//!   new mechanism — the caller applies it once per feature before growing, not wired into
//!   `grow_tree`'s own descent (this is CatBoost's "greedy TS", the un-ordered baseline their
//!   permutation-based anti-leakage scheme improves on — that harder mechanism isn't built here).
//! * [`best_split_with_missing`] — XGBoost/LightGBM's learned missing-value default direction, a
//!   `tMax` over exactly two candidate routings (missing-left vs. missing-right) — not a new
//!   closed form, [`best_split`]'s own fold with the candidate set widened by one bit. **Wired
//!   into [`grow_tree`]** — a row at [`MISSING_BIN`] on the split feature is routed by the learned
//!   direction, stored on `TreeNode::Split` and used by `predict`/`flatten`/`FlatEnsemble` alike.
//!
//! * [`quantile_bin`]/[`bin_dataset_parallel`]/[`train_gbm_from_raw`] — quantile binning of raw
//!   `f64` columns, landed from the sister `boostfold-vs-gbm-engines` research paper's bench
//!   harness (where it was first derived and measured: 52.63s naive-sort → 3.61s closed-form,
//!   sequential; 3.61s again once parallelized across disjoint feature columns). No sort: pass 1
//!   is a `(min,max)` reduce; pass 2 is a coarse coordinate histogram, the SAME order-free
//!   accumulate [`histogram`] already runs for grad/hess (`Web.preduce_schedule_free` licenses any
//!   thread/order interleaving); the `n_bins-1` quantile edges are then a closed-form CDF
//!   interpolation off that histogram's prefix sum — `δS=0`, read the already-built rest state,
//!   never re-search. `bin_dataset_parallel` spreads the per-column work across
//!   `std::thread::scope` (`Web.pmapAt_disjoint_commute`: disjoint feature columns commute in any
//!   interleaving) — this is the SAME "billions of threads, one per node" move the split-search's
//!   own parallelism already rests on, not a fourth mechanism. `NaN` routes to [`MISSING_BIN`],
//!   matching XGBoost/LightGBM's sentinel and feeding directly into [`grow_tree`]'s existing
//!   default-direction routing with no separate missing-value pass.
//!
//! **What this is not (yet):** an oblivious/symmetric-tree assembler (CatBoost's shape — a
//! `apeiron` coordinate lookup by construction over [`oblivious_key`], the natural next rung
//! for genuinely branch-free inference), CatBoost's *ordered* (leakage-safe) target statistic
//! (only the greedy baseline is built), GOSS/EFB/ordered-boosting/multiclass-and-ranking losses,
//! or a quantile SKETCH (this reads one pass of the full column — correct and now proof-licensed,
//! but not the streaming/merge-able sketch LightGBM's own binning uses for datasets that don't fit
//! in memory as raw floats). The mountain is full engine parity, faster; seven closed forms are
//! now proved and reused, four of them the tree-grower's actual default path, not hand-rolled per
//! engine.

use apeiron::map::hashtrinity::{Monoid, Regen, Table};

pub mod plan;
pub mod quant;

pub mod model_file;

pub use model_file::ModelFileError;

pub mod pquery;

/// The per-row/per-bin `(Σgrad, Σhess)` ledger — a leaf's accumulated first- and second-order
/// statistics. A commutative [`Monoid`]: folding rows in any order (any thread, any schedule)
/// lands the same ledger — the streaming law's "certify once, read at any schedule"
/// (`Web.preduce_schedule_free` / `Collapse.streaming_order_free`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LeafStat {
    /// The accumulated first-order gradient `Σgrad`.
    pub grad: f64,
    /// The accumulated second-order Hessian `Σhess`.
    pub hess: f64,
}

impl Monoid for LeafStat {
    fn identity() -> Self {
        LeafStat {
            grad: 0.0,
            hess: 0.0,
        }
    }
    fn combine(self, other: Self) -> Self {
        LeafStat {
            grad: self.grad + other.grad,
            hess: self.hess + other.hess,
        }
    }
}

impl LeafStat {
    /// The Newton leaf value `-Σgrad/(Σhess+λ)` — the `x = B/U` division every gradient-boosting
    /// engine hand-derives (XGBoost `CalcWeight`, LightGBM `CalculateSplittedLeafOutput`, CatBoost
    /// `SolveNewtonEquation`), proved in Lean as `TrainingCollapse.newton_step_lands`.
    #[inline]
    #[must_use]
    pub fn value(&self, lambda: f64) -> f64 {
        -self.grad / (self.hess + lambda)
    }

    /// The split gain `(Σgrad)²/(Σhess+λ)` — XGBoost's `CalcGain`: the loss reduction a leaf's
    /// Newton step buys, before regularization's linear term.
    #[inline]
    #[must_use]
    pub fn gain(&self, lambda: f64) -> f64 {
        (self.grad * self.grad) / (self.hess + lambda)
    }

    /// **The L1-regularized (soft-threshold) Newton leaf value** — XGBoost's `ThresholdL1`:
    /// `dw = -ThresholdL1(Σgrad, α) / (Σhess+λ)`. [`value`] is the `α=0` special case. Proved the
    /// global minimizer of `Σgrad·w + (Σhess+λ)/2·w² + α·|w|` in
    /// `HashTrinity.BoostOps.leafL1_minimizes` (`apeiron/proof/HashTrinity/BoostOps.lean`) —
    /// not previously in this corpus, closed there rather than assumed from XGBoost's citation.
    #[inline]
    #[must_use]
    pub fn value_l1(&self, lambda: f64, alpha: f64) -> f64 {
        if self.grad > alpha {
            -(self.grad - alpha) / (self.hess + lambda)
        } else if self.grad < -alpha {
            -(self.grad + alpha) / (self.hess + lambda)
        } else {
            0.0
        }
    }

    /// **The L1-regularized split gain** — `T(Σgrad,α)²/(Σhess+λ)`, [`gain`]'s `α>0` sibling.
    /// Derived, not independently proved: substituting `leafL1_minimizes`'s minimizer into the
    /// objective gives `obj_min = -½·(Σhess+λ)·value_l1²`, so `gain_l1 = (Σhess+λ)·value_l1²` is
    /// the exact algebraic consequence of the same theorem `value_l1` already cites — the same
    /// identity `gain = (Σhess+λ)·value²` already holds at `α=0`.
    #[inline]
    #[must_use]
    pub fn gain_l1(&self, lambda: f64, alpha: f64) -> f64 {
        (self.hess + lambda) * self.value_l1(lambda, alpha).powi(2)
    }
}

/// **CatBoost's categorical target statistic** — the Bayesian-shrunk mean `(Σy + prior·a) /
/// (count+a)`, the closed form a category's constant prediction should take: shrink toward
/// `prior` with strength `a` instead of the raw (leakage-prone) mean. Proved the global minimizer
/// of the shrinkage objective in `HashTrinity.BoostOps.catTargetStat_minimizes` — the same
/// accumulate-then-divide shape as [`LeafStat::value`], at a different ledger (`Σy`, `count`).
/// `count` is `f64`, not a literal row count: [`remap_categorical_bins`] ranks by `(Σgrad,Σhess)`,
/// where `Σhess` is `count`'s real-valued generalization (`n` for squared error, not in general —
/// the same generalization `LeafStat`'s own weighted fold already makes for the leaf value).
#[inline]
#[must_use]
pub fn categorical_target_stat(sum_y: f64, count: f64, prior: f64, a: f64) -> f64 {
    (sum_y + prior * a) / (count + a)
}

/// **Categorical splitting via target-statistic reordering** — CatBoost's "greedy TS": map each
/// category's coordinate to its [`categorical_target_stat`] against the CURRENT round's ledger
/// (target `-Σgrad`, weight `Σhess`), rank categories by that statistic, and relabel every row's
/// category to its rank. The same ordinal machinery ([`histogram`]/[`best_split`]/[`grow_tree`])
/// then finds the correct split with no new mechanism, exactly as if the category were already an
/// ordered numeric feature — the "greedy" (non-ordered) target statistic CatBoost's own paper
/// names as the naive baseline its permutation-based "ordered" scheme improves on for target
/// leakage. That harder anti-leakage mechanism (holding out each row's own contribution via a
/// random permutation) is **not** implemented here: this ranks every category against the whole
/// current node's ledger, same as every other feature's split search already does.
#[must_use]
pub fn remap_categorical_bins(
    categories: &[u32],
    grad: &[f64],
    hess: &[f64],
    prior: f64,
    a: f64,
) -> Vec<u32> {
    let n_categories = categories.iter().copied().max().map_or(0, |m| m + 1);
    let hist = histogram(categories, grad, hess, n_categories);
    let stats = dense_bins(&hist, n_categories);
    let mut ranked: Vec<(u32, f64)> = stats
        .iter()
        .enumerate()
        .map(|(c, s)| (c as u32, categorical_target_stat(-s.grad, s.hess, prior, a)))
        .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let rank_of: Vec<u32> = ranked.iter().enumerate().fold(
        vec![0u32; n_categories as usize],
        |mut r, (rank, &(cat, _))| {
            r[cat as usize] = rank as u32;
            r
        },
    );
    categories.iter().map(|&c| rank_of[c as usize]).collect()
}

/// **Missing-value default direction** — the split search widened from "which bin" to "which bin,
/// and which side does a missing value go": evaluate both candidate routings (missing joins
/// `left` or `right`) and take the better, a `tMax` over exactly two candidates
/// (`HashTrinity.Op.throne_is_max_merge`) — not a new closed form, the same [`best_split`] fold
/// with the candidate set widened by one bit. `alpha` is [`LeafStat::gain_l1`]'s L1 strength
/// (`0.0` recovers the pure-L2 [`best_split`] case exactly, `value_l1`/`gain_l1`'s own identity at
/// `α=0`). Returns `(bin index, missing_goes_left, gain)`.
///
/// The running left-partial-sum is `Iterator::scan` — the named prefix-fold combinator, not a
/// hand-rolled loop with a captured mutable accumulator.
#[must_use]
pub fn best_split_with_missing(
    bins: &[LeafStat],
    missing: LeafStat,
    lambda: f64,
    alpha: f64,
) -> Option<(usize, bool, f64)> {
    if bins.len() < 2 {
        return None;
    }
    let total: LeafStat = bins.iter().copied().sum::<LeafStat>() + missing;
    let parent_gain = total.gain_l1(lambda, alpha);
    bins.iter()
        .take(bins.len() - 1)
        .enumerate()
        .scan(LeafStat::identity(), |left, (i, &b)| {
            *left = *left + b;
            let right = total - *left;
            // Candidate A: missing joins left. Candidate B: missing joins right.
            let gain_missing_left = (*left + missing).gain_l1(lambda, alpha)
                + right.gain_l1(lambda, alpha)
                - parent_gain;
            let gain_missing_right = left.gain_l1(lambda, alpha)
                + (right + missing).gain_l1(lambda, alpha)
                - parent_gain;
            Some([(i, true, gain_missing_left), (i, false, gain_missing_right)])
        })
        .flatten()
        .fold(None, |acc: Option<(usize, bool, f64)>, cand| match acc {
            None => Some(cand),
            Some(best) if cand.2 > best.2 => Some(cand),
            Some(best) => Some(best),
        })
}

impl std::ops::Add for LeafStat {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        self.combine(other)
    }
}

impl std::ops::Sub for LeafStat {
    type Output = Self;
    /// Exact removal — `(rest + flaw) - flaw = rest`, bit-identical (the Lean
    /// `stage_removal_exact` shape, riding `Collapse.streaming_exact_removal`). This ONE bin's
    /// subtraction is O(1) (two `f64` subtractions, fixed cost). Corrected (Lucas's catch,
    /// 2026-07-06): deriving a WHOLE sibling histogram this way — subtracting every one of
    /// `n_bins` parent/child `LeafStat` pairs — is `O(n_bins)` (`O(2·n_bins)` counting `grad` and
    /// `hess` separately), not `O(1)`. Still a real win when `n_bins ≪ rows` (256 vs. millions,
    /// the usual case), but linear in the bin count, not constant — the earlier docstring/PR
    /// notes calling this "O(1) histogram subtraction" conflated the per-bin primitive's cost
    /// with the aggregate operation's; this is not yet wired into `grow_tree` regardless (see
    /// the module doc's "what this is not (yet)").
    fn sub(self, other: Self) -> Self {
        LeafStat {
            grad: self.grad - other.grad,
            hess: self.hess - other.hess,
        }
    }
}

impl std::iter::Sum for LeafStat {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::identity(), LeafStat::combine)
    }
}

/// Fold a stream of `(grad, hess)` rows into one leaf ledger — schedule-free: any row order, any
/// thread partition, the same ledger.
#[must_use]
pub fn fold_leaf(rows: impl IntoIterator<Item = (f64, f64)>) -> LeafStat {
    rows.into_iter()
        .map(|(grad, hess)| LeafStat { grad, hess })
        .sum()
}

/// Build a feature's histogram — one streaming pass, one `apeiron` accumulate per row, keyed
/// by the row's discretized bin id. This is the split-finder's inner loop in every boosting
/// engine (LightGBM/XGBoost/CatBoost's `FeatureHistogram`), here the shared table's counter face
/// rather than a hand-rolled accumulator array.
///
/// `n_bins` sizes the table's coordinate address space — it is the number of DISTINCT bin values
/// (small: 256, say), not the row count. Fixed 2026-07-06 (a real bug, not a style nit): this used
/// to size the table by `bin_ids.len()` (the row count, up to millions at a tree's root node),
/// which for a `Regen` coordinate table means the backing array itself is that large — a call
/// site with 1M rows and 256 real bins was allocating ~2M slots (`bits_for_dense` rounds up to
/// the next power of two above `cap·8/7`) at ~24 bytes each, ~50 MB, for a histogram that only
/// ever needs 256. At a tree's root node, up to `num_cpus` of these run concurrently (one per
/// feature, [`best_feature_split`]'s parallel sweep) — measured, this was the dominant driver of
/// a 2.16 GB peak against a ~1.0 GB steady state on a 1M-row/100-feature training probe, not
/// thread-spawn overhead (switching to a persistent `rayon` pool alone did not move the number).
///
/// # Panics
/// Panics if `bin_ids`, `grad`, and `hess` have different lengths.
#[must_use]
pub fn histogram(
    bin_ids: &[u32],
    grad: &[f64],
    hess: &[f64],
    n_bins: u32,
) -> Table<u32, LeafStat, Regen<u32>> {
    assert_eq!(bin_ids.len(), grad.len());
    assert_eq!(bin_ids.len(), hess.len());
    let mut t: Table<u32, LeafStat, Regen<u32>> = Table::coordinate_with_capacity(n_bins as usize);
    for i in 0..bin_ids.len() {
        t.accumulate(
            bin_ids[i],
            LeafStat {
                grad: grad[i],
                hess: hess[i],
            },
        );
    }
    t
}

/// Read a histogram out in bin order `0..num_bins`, absent bins as the identity ledger — the
/// dense array a split scan needs, off the sparse table.
#[must_use]
pub fn dense_bins(hist: &Table<u32, LeafStat, Regen<u32>>, num_bins: u32) -> Vec<LeafStat> {
    (0..num_bins)
        .map(|b| hist.get(&b).copied().unwrap_or_default())
        .collect()
}

/// Scan a feature's bins (already in split order) for the best single threshold — the greedy
/// split-finder every boosting engine runs, as one gain-maximizing fold over the cumulative
/// left/right ledgers. Returns `(bin index of the best left/right cut, gain over the unsplit
/// parent)`, or `None` if there are fewer than two bins.
#[must_use]
pub fn best_split(bins: &[LeafStat], lambda: f64) -> Option<(usize, f64)> {
    if bins.len() < 2 {
        return None;
    }
    let total: LeafStat = bins.iter().copied().sum();
    let parent_gain = total.gain(lambda);
    let mut left = LeafStat::identity();
    let mut best: Option<(usize, f64)> = None;
    for (i, &b) in bins.iter().enumerate().take(bins.len() - 1) {
        left = left + b;
        let right = total - left;
        let gain = left.gain(lambda) + right.gain(lambda) - parent_gain;
        if best.is_none_or(|(_, best_gain)| gain > best_gain) {
            best = Some((i, gain));
        }
    }
    best
}

/// The oblivious/symmetric-tree lookup — a CatBoost-shaped leaf: `depth` binary feature decisions
/// (each `bin <= threshold`) packed into one key, addressed in O(1) by [`apeiron`]'s coordinate
/// table rather than walked node-by-node. `decisions[i]` is the `i`-th split's `true`/`false`
/// outcome for one row; the returned key is stable across rows with the same decision pattern, so
/// a `Table<u32, LeafStat, Regen<u32>>` built by [`histogram`]-style accumulation over these keys
/// *is* the oblivious tree's leaf table.
#[must_use]
pub fn oblivious_key(decisions: &[bool]) -> u32 {
    let mut key: u32 = 0;
    for &d in decisions {
        key = (key << 1) | u32::from(d);
    }
    key
}

// ═══════════════════════════════════════════════════════════════════
// Quantile binning — raw f64 columns into the discrete bin ids histogram/
// grow_tree/train_gbm already consume. Landed from the boostfold-vs-gbm-
// engines bench harness where it was derived and first measured.
// ═══════════════════════════════════════════════════════════════════

/// Coarse coordinate-histogram resolution for [`quantile_bin`]'s CDF read-off — large enough that
/// the interpolated quantile edges track an exact sort's closely (checked against a naive-sort
/// reference in tests), small enough that the histogram pass stays `O(N)`, not `O(N log N)`.
const COARSE_BUCKETS: usize = 1 << 16;

/// **Closed-form quantile binning — no sort.** Pass 1: `(min, max)` over the non-`NaN` values.
/// Pass 2: a coarse coordinate histogram (`counts[coord(v)] += 1`) — the same order-free
/// accumulate [`histogram`] already runs for grad/hess (`Web.preduce_schedule_free`: any
/// order/thread interleaving lands the same histogram). Pass 3: the `n_bins-1` quantile edges are
/// a direct closed-form interpolation off that histogram's prefix-sum CDF — read the already-built
/// rest state, never re-search (`δS=0`). Pass 4: one `O(N log n_bins)` assignment scan (binary
/// search over the fixed, small edge array) — not the sort this replaces. Measured (the sister
/// `boostfold-vs-gbm-engines` bench, 10M rows): 52.63s naive-sort → 3.61s closed-form, one
/// feature column, sequential. `NaN` entries route to [`MISSING_BIN`], matching XGBoost/
/// LightGBM's missing-value sentinel and feeding straight into [`grow_tree`]'s existing
/// default-direction routing — no separate missing-value pass needed.
/// Fit quantile bin edges for one column — the boundaries [`quantile_bin`] derives internally,
/// exposed so a caller can bin HELD-OUT data (a test set, new rows at inference) with the SAME
/// edges training fit, via [`apply_quantile_edges`] — [`train_gbm_from_raw`] bins its own training
/// columns but has no way to hand a caller back the edges it used, so out-of-sample inference on
/// raw (unbinned) rows had no correct path before this. A column with no present (non-`NaN`)
/// values fits no edges (empty); [`apply_quantile_edges`] then routes every `NaN` value to
/// [`MISSING_BIN`] regardless (a per-value test, not a property of the fitted edges), so this
/// degenerates correctly with no special case needed.
#[must_use]
pub fn fit_quantile_edges(col: &[f64], n_bins: u32) -> Vec<f64> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut n_present: u64 = 0;
    for &v in col {
        if v.is_nan() {
            continue;
        }
        n_present += 1;
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if n_present == 0 {
        return Vec::new();
    }
    let range = (hi - lo).max(f64::MIN_POSITIVE);
    let scale = COARSE_BUCKETS as f64 / range;
    let coord = |v: f64| -> usize { (((v - lo) * scale) as usize).min(COARSE_BUCKETS - 1) };

    let mut counts = vec![0u32; COARSE_BUCKETS];
    for &v in col {
        if !v.is_nan() {
            counts[coord(v)] += 1;
        }
    }

    let mut prefix = vec![0u64; COARSE_BUCKETS + 1];
    let mut cum = 0u64;
    for b in 0..COARSE_BUCKETS {
        cum += counts[b] as u64;
        prefix[b + 1] = cum;
    }
    let total = prefix[COARSE_BUCKETS];

    let mut edges = Vec::with_capacity(n_bins.saturating_sub(1) as usize);
    for i in 1..n_bins as usize {
        let target = (i as u64 * total) / n_bins as u64;
        let b = prefix
            .partition_point(|&c| c <= target)
            .saturating_sub(1)
            .min(COARSE_BUCKETS - 1);
        let bucket_lo = lo + b as f64 / scale;
        let bucket_width = 1.0 / scale;
        let within = if counts[b] > 0 {
            (target - prefix[b]) as f64 / counts[b] as f64
        } else {
            0.0
        };
        edges.push(bucket_lo + within * bucket_width);
    }
    edges
}

/// Bin a column against previously-fit edges ([`fit_quantile_edges`]) — the portable half: apply
/// TRAIN-fit boundaries to any data (a test set, new inference rows) so it lands in the SAME bin
/// coordinates a trained model's trees were grown against. `NaN` routes to [`MISSING_BIN`],
/// matching [`quantile_bin`]'s own convention.
#[must_use]
pub fn apply_quantile_edges(col: &[f64], edges: &[f64]) -> Vec<u32> {
    col.iter().map(|&v| quantile_edge_bin(v, edges)).collect()
}

/// Bin a single raw feature against already-fitted edges without allocating a
/// one-element column. The same strict boundary and missing-value rule is
/// shared by training and inference.
#[must_use]
#[inline]
pub fn quantile_edge_bin(value: f64, edges: &[f64]) -> u32 {
    if value.is_nan() {
        MISSING_BIN
    } else {
        edges.partition_point(|&edge| edge < value) as u32
    }
}

/// Bin one column — [`fit_quantile_edges`] then [`apply_quantile_edges`] against itself. Kept as
/// the single-column, single-pass entry point most callers want; split into the two halves above
/// for callers (like a real train/test split) that must reuse train-fit edges on held-out data.
#[must_use]
pub fn quantile_bin(col: &[f64], n_bins: u32) -> Vec<u32> {
    let edges = fit_quantile_edges(col, n_bins);
    apply_quantile_edges(col, &edges)
}

/// Bin every feature column in parallel — disjoint columns commute in any interleaving
/// (`Web.pmapAt_disjoint_commute`), the same license the split-search's own per-feature
/// parallelism already rests on ([`best_feature_split`]). `columns[f]` is feature `f`'s raw
/// values, one entry per row — the same column-major convention [`grow_tree`]'s `feature_bins`
/// already uses, so the result is a drop-in `feature_bins` argument.
///
/// Runs on `rayon`'s global, PERSISTENT work-stealing pool rather than `std::thread::scope`
/// spawning fresh OS threads per call — this function is called once per training run, so it
/// matters less here than in [`best_feature_split`] (called at every tree node), but both share
/// the same pool for one consistent story: the process creates its worker threads once, ever.
#[must_use]
pub fn bin_dataset_parallel(columns: &[Vec<f64>], n_bins: u32) -> Vec<Vec<u32>> {
    use rayon::prelude::*;
    columns
        .par_iter()
        .map(|col| quantile_bin(col, n_bins))
        .collect()
}

/// Train a squared-error ensemble directly from raw feature columns — bins with
/// [`bin_dataset_parallel`], then runs the exact same [`train_gbm`] every other entry point uses.
/// The convenience wrapper for the common case; call [`bin_dataset_parallel`]/[`train_gbm`]
/// separately to reuse one binning across several training runs (the binning cost need not be
/// paid per run — the same "certify the rest state once" streaming-law shape [`histogram`]
/// already rests on).
///
/// Takes `raw_columns` BY VALUE, not by reference (fixed 2026-07-06, a real bug, not a style
/// nit): a first cut borrowed it, which meant the caller's own copy stayed alive for the ENTIRE
/// training call (this function bins internally and never hands control back before training
/// starts) — on a 10M-row/100-feature run that's the raw `Vec<Vec<f64>>` (~6.4 GB for 8M training
/// rows) held alongside the `feature_bins` this function builds internally (~3.2 GB), for no
/// reason, on top of whatever `grow_tree` itself needs. Owning `raw_columns` lets it be dropped
/// the moment binning finishes, before the (by far longer) training phase runs at all. If a
/// caller genuinely needs the raw columns again afterward, that is exactly the case
/// [`bin_dataset_parallel`]/[`train_gbm`] called separately is for — this wrapper's whole point is
/// "don't keep the intermediate representation around."
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn train_gbm_from_raw(
    raw_columns: Vec<Vec<f64>>,
    y: &[f64],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
    n_rounds: u32,
    learning_rate: f64,
    loss: Loss,
) -> GbmModel {
    let feature_bins = bin_dataset_parallel(&raw_columns, n_bins);
    drop(raw_columns);
    train_gbm(
        &feature_bins,
        y,
        n_bins,
        lambda,
        alpha,
        max_depth,
        min_rows_leaf,
        n_rounds,
        learning_rate,
        loss,
    )
}

// ═══════════════════════════════════════════════════════════════════
// Tree growth and inference — the recursive/iterative extension of the
// leaf/split primitive above into an actual trained ensemble.
// ═══════════════════════════════════════════════════════════════════

/// The missing-value sentinel bin id — a row whose feature value was absent at binning time
/// carries this coordinate instead of `0..n_bins`. [`best_feature_split`] separates rows at this
/// sentinel from the dense histogram and routes them via the learned [`best_split_with_missing`]
/// direction, XGBoost/LightGBM's default-direction mechanism.
pub const MISSING_BIN: u32 = u32::MAX;

/// A greedy regression tree, general (possibly asymmetric) shape — the same shape XGBoost's
/// depthwise and LightGBM's leafwise growth both produce: each node independently runs
/// [`best_split`] over its own row partition and recurses. Inference (`predict`) is a per-row
/// forward pass with no separate "train" mechanism — the tree, once grown, IS the fold applied at
/// read time (`model_is_three_faces`'s reflex: a model is a seed + a fold).
#[derive(Clone, Debug)]
pub enum TreeNode {
    /// A leaf's Newton-step value ([`LeafStat::value_l1`]).
    Leaf {
        /// The closed-form leaf value.
        value: f64,
    },
    /// A binary split: rows with `feature`'s bin `<= bin` go `left`, else `right` — the same
    /// partition [`best_split`]'s cut index already means. A row at [`MISSING_BIN`] ignores the
    /// comparison and routes by `missing_goes_left` instead (the learned default direction).
    Split {
        /// The feature index this node splits on.
        feature: usize,
        /// The cut bin: `bin_id <= bin` routes left.
        bin: u32,
        /// Where a [`MISSING_BIN`] row goes — the learned default direction
        /// ([`best_split_with_missing`]), not a fixed convention.
        missing_goes_left: bool,
        /// The left (`<= bin`, or missing when `missing_goes_left`) subtree.
        left: Box<TreeNode>,
        /// The right (`> bin`, or missing when `!missing_goes_left`) subtree.
        right: Box<TreeNode>,
    },
}

impl TreeNode {
    /// The forward pass for one row — walk from the root using the row's own already-binned
    /// feature values (`row_bins[feature]`), return the leaf's value. No mutation, no training
    /// step: inference IS this fold, run at read time.
    #[must_use]
    pub fn predict(&self, row_bins: &[u32]) -> f64 {
        match self {
            TreeNode::Leaf { value } => *value,
            TreeNode::Split {
                feature,
                bin,
                missing_goes_left,
                left,
                right,
            } => {
                let goes_left = if row_bins[*feature] == MISSING_BIN {
                    *missing_goes_left
                } else {
                    row_bins[*feature] <= *bin
                };
                if goes_left {
                    left.predict(row_bins)
                } else {
                    right.predict(row_bins)
                }
            }
        }
    }

    /// Hand-rolled serialization (no serde): a 1-byte tag (`0` = Leaf, `1` = Split) then the
    /// node's own fields, recursing into `left`/`right` depth-first for a `Split`.
    pub fn to_bytes(&self, out: &mut Vec<u8>) {
        match self {
            TreeNode::Leaf { value } => {
                out.push(0);
                out.extend_from_slice(&value.to_le_bytes());
            }
            TreeNode::Split {
                feature,
                bin,
                missing_goes_left,
                left,
                right,
            } => {
                out.push(1);
                out.extend_from_slice(&(*feature as u64).to_le_bytes());
                out.extend_from_slice(&bin.to_le_bytes());
                out.push(u8::from(*missing_goes_left));
                left.to_bytes(out);
                right.to_bytes(out);
            }
        }
    }

    /// Read one [`TreeNode`] (and, for a `Split`, its whole subtree) from the file's reader,
    /// which has already consumed the container header. Every field read is checked, so a
    /// short or damaged body is a [`ModelFileError`], never a panic. The `missing_goes_left`
    /// byte is strict — the format only ever writes `0` or `1`.
    fn from_bytes(r: &mut model_file::Reader<'_>) -> Result<TreeNode, ModelFileError> {
        let at = r.pos();
        match r.u8()? {
            0 => {
                let value = r.f64()?;
                Ok(TreeNode::Leaf { value })
            }
            1 => {
                let feature =
                    usize::try_from(r.u64()?).map_err(|_| ModelFileError::InvalidShape {
                        offset: at + 1,
                        reason: "feature index does not fit usize",
                    })?;
                let bin = r.u32()?;
                let missing_at = r.pos();
                let missing_goes_left = match r.u8()? {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(ModelFileError::InvalidTag {
                            offset: missing_at,
                            value: other,
                        });
                    }
                };
                let left = Box::new(TreeNode::from_bytes(r)?);
                let right = Box::new(TreeNode::from_bytes(r)?);
                Ok(TreeNode::Split {
                    feature,
                    bin,
                    missing_goes_left,
                    left,
                    right,
                })
            }
            other => Err(ModelFileError::InvalidTag {
                offset: at,
                value: other,
            }),
        }
    }

    /// Flatten to a struct-of-arrays a GPU/SIMT lane can index without pointer-chasing — the same
    /// two ops `Song/Simt` (purged from song by `7ae291e`, 2026-07-01)'s proven `opToSpv` already renders byte-exact: a split node is
    /// `tCmp` (`OpSLessThan`, opcode 177) on `row_bins[feature]` vs `bin`, a leaf is the `aAdd`
    /// (`OpIAdd`, opcode 128) accumulate target. Recursion builds the arrays (no loop): each call
    /// pushes its own node then recurses into its children, patching their indices back in.
    #[must_use]
    pub fn flatten(&self) -> FlatTree {
        fn go(node: &TreeNode, ft: &mut FlatTree) -> i32 {
            let idx = ft.feature.len() as i32;
            match node {
                TreeNode::Leaf { value } => {
                    ft.feature.push(-1);
                    ft.bin.push(-1);
                    ft.missing_left.push(false);
                    ft.left.push(-1);
                    ft.right.push(-1);
                    ft.value.push(*value);
                }
                TreeNode::Split {
                    feature,
                    bin,
                    missing_goes_left,
                    left,
                    right,
                } => {
                    ft.feature.push(*feature as i32);
                    ft.bin.push(*bin as i32);
                    ft.missing_left.push(*missing_goes_left);
                    ft.left.push(-1);
                    ft.right.push(-1);
                    ft.value.push(0.0);
                    let left_idx = go(left, ft);
                    let right_idx = go(right, ft);
                    ft.left[idx as usize] = left_idx;
                    ft.right[idx as usize] = right_idx;
                }
            }
            idx
        }
        let mut ft = FlatTree::default();
        go(self, &mut ft);
        ft
    }

    /// Tree depth (a leaf has depth 0) — for reporting, not part of inference.
    #[must_use]
    pub fn depth(&self) -> u32 {
        match self {
            TreeNode::Leaf { .. } => 0,
            TreeNode::Split { left, right, .. } => 1 + left.depth().max(right.depth()),
        }
    }
}

/// One tree, struct-of-arrays — the array-indexed form a GPU lane (or an x86 `Metal.Isa` decode)
/// walks without pointer-chasing: node `i` is a leaf iff `feature[i] < 0`.
#[derive(Clone, Debug, Default)]
pub struct FlatTree {
    /// Split feature index per node, `-1` at leaves.
    pub feature: Vec<i32>,
    /// Split cut-bin per node, `-1` at leaves.
    pub bin: Vec<i32>,
    /// Where a [`MISSING_BIN`] row goes at this node — meaningless at leaves.
    pub missing_left: Vec<bool>,
    /// Left-child node index, `-1` at leaves.
    pub left: Vec<i32>,
    /// Right-child node index, `-1` at leaves.
    pub right: Vec<i32>,
    /// Leaf value, valid only where `feature[i] < 0`.
    pub value: Vec<f64>,
}

impl FlatTree {
    /// Node count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.feature.len()
    }

    /// True if this flattened tree has no nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.feature.is_empty()
    }

    /// The same forward pass as [`TreeNode::predict`], over the flat form — the reference this
    /// crate's own GPU/native lowering is checked against, not a separate algorithm.
    #[must_use]
    pub fn predict(&self, row_bins: &[u32]) -> f64 {
        fn walk(ft: &FlatTree, node: usize, row_bins: &[u32]) -> f64 {
            if ft.feature[node] < 0 {
                return ft.value[node];
            }
            let feature = ft.feature[node] as usize;
            let bin = ft.bin[node];
            let goes_left = if row_bins[feature] == MISSING_BIN {
                ft.missing_left[node]
            } else {
                (row_bins[feature] as i32) <= bin
            };
            if goes_left {
                walk(ft, ft.left[node] as usize, row_bins)
            } else {
                walk(ft, ft.right[node] as usize, row_bins)
            }
        }
        walk(self, 0, row_bins)
    }
}

/// A whole ensemble flattened into one contiguous node buffer — every tree's `FlatTree` laid end
/// to end, `tree_offset[t]` the start index of tree `t`'s nodes. This is the exact form the GPU
/// forward-pass kernel reads: one lane per row, one thread walks every tree's nodes in this buffer
/// via `tCmp` (the split test) and accumulates via `aAdd` (`base_score + lr · Σ leaf`).
#[derive(Clone, Debug, Default)]
pub struct FlatEnsemble {
    /// Every tree's nodes, concatenated.
    pub feature: Vec<i32>,
    /// Every tree's nodes, concatenated.
    pub bin: Vec<i32>,
    /// Every tree's nodes, concatenated.
    pub missing_left: Vec<bool>,
    /// Every tree's nodes, concatenated (indices are GLOBAL into this buffer, not per-tree).
    pub left: Vec<i32>,
    /// Every tree's nodes, concatenated (indices are GLOBAL into this buffer, not per-tree).
    pub right: Vec<i32>,
    /// Every tree's nodes, concatenated.
    pub value: Vec<f64>,
    /// Node index each tree's root starts at, length `n_trees`.
    pub tree_offset: Vec<i32>,
    /// The ensemble's shrinkage.
    pub learning_rate: f64,
    /// The ensemble's initial constant prediction.
    pub base_score: f64,
}

impl GbmModel {
    /// Flatten every tree into one contiguous global-index buffer — the GPU/native-lowering
    /// input form. Recursion (via [`TreeNode::flatten`]) builds each tree's local arrays; folding
    /// them into one buffer with a running offset is the same append-and-recurse shape, not a
    /// bare index loop: each tree's contribution is independent (`Web.pmapAt_disjoint_commute` —
    /// disjoint trees), so building tree `t`'s global-offset slice never depends on tree `t+1`.
    #[must_use]
    pub fn flatten(&self) -> FlatEnsemble {
        fn fold_in(mut acc: FlatEnsemble, tree: &TreeNode) -> FlatEnsemble {
            let base = acc.feature.len() as i32;
            let local = tree.flatten();
            acc.tree_offset.push(base);
            acc.feature.extend(local.feature);
            acc.bin.extend(local.bin);
            acc.missing_left.extend(local.missing_left);
            acc.left.extend(
                local
                    .left
                    .iter()
                    .map(|&i| if i < 0 { -1 } else { i + base }),
            );
            acc.right.extend(
                local
                    .right
                    .iter()
                    .map(|&i| if i < 0 { -1 } else { i + base }),
            );
            acc.value.extend(local.value);
            acc
        }
        let mut ensemble = self.trees.iter().fold(FlatEnsemble::default(), fold_in);
        ensemble.learning_rate = self.learning_rate;
        ensemble.base_score = self.base_score;
        ensemble
    }
}

impl FlatEnsemble {
    /// The reference forward pass over the flattened form — `base_score + lr · Σ tree.predict`,
    /// walking each tree from its `tree_offset`. What the GPU kernel is checked against.
    #[must_use]
    pub fn predict_row(&self, row_bins: &[u32]) -> f64 {
        fn walk(e: &FlatEnsemble, node: usize, row_bins: &[u32]) -> f64 {
            if e.feature[node] < 0 {
                return e.value[node];
            }
            let feature = e.feature[node] as usize;
            let bin = e.bin[node];
            let goes_left = if row_bins[feature] == MISSING_BIN {
                e.missing_left[node]
            } else {
                (row_bins[feature] as i32) <= bin
            };
            if goes_left {
                walk(e, e.left[node] as usize, row_bins)
            } else {
                walk(e, e.right[node] as usize, row_bins)
            }
        }
        let contribution: f64 = self
            .tree_offset
            .iter()
            .map(|&root| walk(self, root as usize, row_bins))
            .sum();
        self.base_score + self.learning_rate * contribution
    }
}

/// One feature's candidate split at this node — the unit of work [`best_feature_split`]'s
/// parallel sweep distributes across threads. A plain function (not a closure): every argument
/// is explicit, so it needs no capture and is trivially shared across `std::thread::scope`
/// threads with no `Sync` bound to reason about.
#[allow(clippy::too_many_arguments)]
fn eval_feature_split(
    feat: usize,
    bins_for_feat: &[u32],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
) -> Option<(usize, usize, bool, f64)> {
    let (missing_rows, present_rows): (Vec<u32>, Vec<u32>) = rows
        .iter()
        .copied()
        .partition(|&r| bins_for_feat[r as usize] == MISSING_BIN);
    if present_rows.len() < 2 {
        return None;
    }
    let missing: LeafStat = missing_rows
        .iter()
        .map(|&r| LeafStat {
            grad: grad[r as usize],
            hess: hess[r as usize],
        })
        .sum();
    let bin_ids: Vec<u32> = present_rows
        .iter()
        .map(|&r| bins_for_feat[r as usize])
        .collect();
    let g: Vec<f64> = present_rows.iter().map(|&r| grad[r as usize]).collect();
    let h: Vec<f64> = present_rows.iter().map(|&r| hess[r as usize]).collect();
    let hist = histogram(&bin_ids, &g, &h, n_bins);
    let bins = dense_bins(&hist, n_bins);
    best_split_with_missing(&bins, missing, lambda, alpha)
        .map(|(split_at, missing_left, gain)| (feat, split_at, missing_left, gain))
}

/// The better of two split candidates by gain — the max-fold's merge, named so both the
/// sequential and parallel paths of [`best_feature_split`] share one comparison rule.
fn pick_better_split(
    acc: Option<(usize, usize, bool, f64)>,
    cand: (usize, usize, bool, f64),
) -> Option<(usize, usize, bool, f64)> {
    match acc {
        None => Some(cand),
        Some(best) if cand.3 > best.3 => Some(cand),
        Some(best) => Some(best),
    }
}

/// The best `(feature, bin, missing_goes_left, gain)` across every feature at one node — a
/// commutative-monoid **max-fold** over the feature axis (`Web.preduce`'s shape: `∑`/`max` over
/// disjoint per-node contributions, order-free — `Web.preduce_schedule_free`), run as a
/// `std::thread::scope` parallel sweep across disjoint feature chunks
/// (`Web.pmapAt_disjoint_commute`: sweeps touching disjoint nodes — here, disjoint feature
/// columns — commute in any interleaving, deploy them simultaneously). This is the SAME license
/// [`bin_dataset_parallel`] already rests on, applied to the split-search itself, landing the
/// `boostfold-vs-gbm-engines` bench harness's `best_split_over_features_parallel` (measured there:
/// 8.62s sequential -> 1.89s parallel, one iteration, 100 features) into the crate's actual
/// tree-growth path rather than leaving it a bench-only derivation. Rows at [`MISSING_BIN`] are
/// separated (`Iterator::partition`, not a loop) before the histogram is built, and routed by
/// [`best_split_with_missing`]'s learned default direction; `alpha` is [`LeafStat::gain_l1`]'s L1
/// strength (`0.0` recovers the pure-L2 case exactly).
fn best_feature_split(
    feature_bins: &[Vec<u32>],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
) -> Option<(usize, usize, bool, f64)> {
    // `rayon`'s global pool, not `std::thread::scope` — this function runs at EVERY tree node
    // (up to 2^max_depth-1 times per tree, times n_rounds trees), so a fresh `std::thread::scope`
    // here means thousands of short-lived thread spawns over a full training run. Measured
    // separately (not conflated): switching to `rayon`'s persistent pool alone did NOT move peak
    // RSS (`MALLOC_ARENA_MAX=1` didn't either, ruling out glibc arena churn specifically) — the
    // actual driver was `histogram`'s capacity bug (fixed alongside, see its doc comment). Kept
    // the persistent pool anyway: it is still the right primitive for a call site this hot, even
    // though it was not, in the end, the dominant cost here.
    use rayon::prelude::*;
    feature_bins
        .par_iter()
        .enumerate()
        .filter_map(|(feat, bins_for_feat)| {
            eval_feature_split(feat, bins_for_feat, grad, hess, rows, n_bins, lambda, alpha)
        })
        .reduce_with(|a, b| pick_better_split(Some(a), b).unwrap())
}

/// Grow one greedy regression tree to `max_depth` — pure recursion on the row partition (no
/// imperative loop anywhere in the descent): each node folds [`best_feature_split`] over its own
/// row subset, partitions by the winner (missing rows routed by the learned default direction),
/// and recurses left/right. The recursion bottoms out — `max_depth = 0`, an unsplittable
/// partition, or a non-positive-gain winner — at a leaf whose value is
/// [`LeafStat::value_l1`]'s closed form (`alpha=0.0` for the pure-L2 case).
///
/// `feature_bins[f][r]` is feature `f`'s bin id for row `r` (column-major, pre-binned — binning
/// itself is out of this crate's scope, same as [`histogram`]'s `bin_ids` parameter). A row
/// missing feature `f` carries [`MISSING_BIN`] instead of `0..n_bins`.
#[must_use]
pub fn grow_tree(
    feature_bins: &[Vec<u32>],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
) -> TreeNode {
    // B15's lever, wired in: build the root's per-feature histograms once, then recurse deriving each
    // LARGER sibling by subtraction (`grow_tree_h`) instead of rebuilding every node from scratch.
    let hists = build_hists(feature_bins, grad, hess, rows, n_bins);
    grow_tree_h(
        feature_bins,
        grad,
        hess,
        rows,
        &hists,
        n_bins,
        lambda,
        alpha,
        max_depth,
        min_rows_leaf,
    )
}

/// Per-feature histogram at a node: dense bins, the missing-row aggregate, and the present-row count
/// (`eval_feature_split`'s `< 2` guard). The unit the subtraction trick carries down the tree.
type FeatHist = (Vec<LeafStat>, LeafStat, u32);

/// Build every feature's histogram for a row set — the parallel sweep across disjoint feature columns
/// (`Web.pmapAt_disjoint_commute`). This is the cost the subtraction trick avoids paying twice: at a
/// split only the SMALLER child pays it; the larger is derived by [`sub_hists`].
fn build_hists(
    feature_bins: &[Vec<u32>],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    n_bins: u32,
) -> Vec<FeatHist> {
    use rayon::prelude::*;
    feature_bins
        .par_iter()
        .map(|bf| {
            let (miss_rows, pres_rows): (Vec<u32>, Vec<u32>) = rows
                .iter()
                .copied()
                .partition(|&r| bf[r as usize] == MISSING_BIN);
            let missing: LeafStat = miss_rows
                .iter()
                .map(|&r| LeafStat {
                    grad: grad[r as usize],
                    hess: hess[r as usize],
                })
                .sum();
            let bin_ids: Vec<u32> = pres_rows.iter().map(|&r| bf[r as usize]).collect();
            let g: Vec<f64> = pres_rows.iter().map(|&r| grad[r as usize]).collect();
            let h: Vec<f64> = pres_rows.iter().map(|&r| hess[r as usize]).collect();
            (
                dense_bins(&histogram(&bin_ids, &g, &h, n_bins), n_bins),
                missing,
                pres_rows.len() as u32,
            )
        })
        .collect()
}

/// The larger sibling = `parent − smaller`, per feature — `Web`'s exact removal
/// (`Collapse.streaming_exact_removal`, [`LeafStat::sub`]) across every bin. `O(n_features · n_bins)`,
/// independent of the larger child's row count — the whole point of the trick.
fn sub_hists(parent: &[FeatHist], smaller: &[FeatHist]) -> Vec<FeatHist> {
    parent
        .iter()
        .zip(smaller)
        .map(|((pb, pm, pc), (sb, sm, sc))| {
            (
                pb.iter().zip(sb).map(|(&p, &s)| p - s).collect(),
                *pm - *sm,
                pc - sc,
            )
        })
        .collect()
}

/// The best split over PRECOMPUTED histograms (no rebuild) — the same max-fold as
/// [`best_feature_split`], reading the carried-down ledgers.
fn best_split_from_hists(
    hists: &[FeatHist],
    lambda: f64,
    alpha: f64,
) -> Option<(usize, usize, bool, f64)> {
    use rayon::prelude::*;
    hists
        .par_iter()
        .enumerate()
        .filter_map(|(feat, (bins, missing, present))| {
            if *present < 2 {
                return None;
            }
            best_split_with_missing(bins, *missing, lambda, alpha)
                .map(|(split_at, missing_left, gain)| (feat, split_at, missing_left, gain))
        })
        .reduce_with(|a, b| pick_better_split(Some(a), b).unwrap())
}

/// Grow the tree WITH histogram subtraction (B15's lever): at each split build only the smaller
/// child's histograms and derive the larger by `parent − smaller` ([`sub_hists`]), so per level the
/// histogram-build cost is bounded by HALF the rows, not all — LightGBM's subtraction trick on the
/// proved-exact [`LeafStat::sub`]. Same splits and leaves as the scratch-rebuild recursion up to f64
/// summation order in the derived sibling.
/// Reference scratch-rebuild recursion (pre-B15) — each node rebuilds every feature histogram over
/// its own rows via [`best_feature_split`]. Kept ONLY to A/B the subtraction speedup.
#[allow(clippy::too_many_arguments)]
pub fn grow_tree_scratch(
    feature_bins: &[Vec<u32>],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
) -> TreeNode {
    let stat: LeafStat = rows
        .iter()
        .map(|&r| LeafStat {
            grad: grad[r as usize],
            hess: hess[r as usize],
        })
        .sum();
    let leaf = || TreeNode::Leaf {
        value: stat.value_l1(lambda, alpha),
    };
    if max_depth == 0 || rows.len() < min_rows_leaf * 2 {
        return leaf();
    }
    match best_feature_split(feature_bins, grad, hess, rows, n_bins, lambda, alpha) {
        None => leaf(),
        Some((_, _, _, gain)) if gain <= 0.0 => leaf(),
        Some((feature, bin, mgl, _)) => {
            let (lr, rr): (Vec<u32>, Vec<u32>) = rows.iter().partition(|&&r| {
                let b = feature_bins[feature][r as usize];
                if b == MISSING_BIN {
                    mgl
                } else {
                    (b as usize) <= bin
                }
            });
            if lr.len() < min_rows_leaf || rr.len() < min_rows_leaf {
                return leaf();
            }
            let left = grow_tree_scratch(
                feature_bins,
                grad,
                hess,
                &lr,
                n_bins,
                lambda,
                alpha,
                max_depth - 1,
                min_rows_leaf,
            );
            let right = grow_tree_scratch(
                feature_bins,
                grad,
                hess,
                &rr,
                n_bins,
                lambda,
                alpha,
                max_depth - 1,
                min_rows_leaf,
            );
            TreeNode::Split {
                feature,
                bin: bin as u32,
                missing_goes_left: mgl,
                left: Box::new(left),
                right: Box::new(right),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grow_tree_h(
    feature_bins: &[Vec<u32>],
    grad: &[f64],
    hess: &[f64],
    rows: &[u32],
    hists: &[FeatHist],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
) -> TreeNode {
    let stat: LeafStat = rows
        .iter()
        .map(|&r| LeafStat {
            grad: grad[r as usize],
            hess: hess[r as usize],
        })
        .sum();
    let leaf = || TreeNode::Leaf {
        value: stat.value_l1(lambda, alpha),
    };
    if max_depth == 0 || rows.len() < min_rows_leaf * 2 {
        return leaf();
    }
    match best_split_from_hists(hists, lambda, alpha) {
        None => leaf(),
        Some((_, _, _, gain)) if gain <= 0.0 => leaf(),
        Some((feature, bin, missing_goes_left, _gain)) => {
            let (left_rows, right_rows): (Vec<u32>, Vec<u32>) = rows.iter().partition(|&&r| {
                let b = feature_bins[feature][r as usize];
                if b == MISSING_BIN {
                    missing_goes_left
                } else {
                    (b as usize) <= bin
                }
            });
            if left_rows.len() < min_rows_leaf || right_rows.len() < min_rows_leaf {
                return leaf();
            }
            // Build only the SMALLER child's histograms; derive the larger by subtraction.
            let smaller_is_left = left_rows.len() <= right_rows.len();
            let smaller_rows: &[u32] = if smaller_is_left {
                &left_rows
            } else {
                &right_rows
            };
            let smaller_hists = build_hists(feature_bins, grad, hess, smaller_rows, n_bins);
            let larger_hists = sub_hists(hists, &smaller_hists);
            let (left_hists, right_hists): (&[FeatHist], &[FeatHist]) = if smaller_is_left {
                (&smaller_hists, &larger_hists)
            } else {
                (&larger_hists, &smaller_hists)
            };
            let left = grow_tree_h(
                feature_bins,
                grad,
                hess,
                &left_rows,
                left_hists,
                n_bins,
                lambda,
                alpha,
                max_depth - 1,
                min_rows_leaf,
            );
            let right = grow_tree_h(
                feature_bins,
                grad,
                hess,
                &right_rows,
                right_hists,
                n_bins,
                lambda,
                alpha,
                max_depth - 1,
                min_rows_leaf,
            );
            TreeNode::Split {
                feature,
                bin: bin as u32,
                missing_goes_left,
                left: Box::new(left),
                right: Box::new(right),
            }
        }
    }
}

/// A trained gradient-boosted ensemble — `base_score` plus `learning_rate`-scaled trees. This IS
/// the model: no separate weights tensor, the trees themselves are the seed
/// (`THE_HASHMAP_PATH`'s "a model is a `.seed`; inference is the fold over input through it").
#[derive(Clone, Debug)]
pub struct GbmModel {
    /// The grown trees, in boosting order.
    pub trees: Vec<TreeNode>,
    /// The shrinkage applied to every tree's contribution.
    pub learning_rate: f64,
    /// The initial constant prediction (the mean of `y`, or its log-odds under [`Loss::Logistic`]).
    pub base_score: f64,
    /// The loss this model was trained under — determines whether [`predict_row`](Self::predict_row)
    /// is already the prediction (`Squared`) or a logit needing [`predict_proba_row`](Self::predict_proba_row)'s
    /// sigmoid (`Logistic`).
    pub loss: Loss,
}

impl GbmModel {
    /// The forward pass for one row: `base_score + learning_rate * Σ tree.predict(row)`. The
    /// entire "inference" mechanism — no separate apply/serialize step, the trees ARE the model.
    /// This is the RAW SCORE: under [`Loss::Logistic`] that is the logit, not a probability —
    /// use [`predict_proba_row`](Self::predict_proba_row) for a calibrated `[0,1]` read.
    #[must_use]
    pub fn predict_row(&self, row_bins: &[u32]) -> f64 {
        self.base_score
            + self.learning_rate * self.trees.iter().map(|t| t.predict(row_bins)).sum::<f64>()
    }

    /// The calibrated `[0,1]` prediction — `predict_row` unchanged under [`Loss::Squared`],
    /// sigmoid'd under [`Loss::Logistic`] (the logit becomes a probability only here, at read
    /// time; every training-time computation stayed on the logit scale).
    #[must_use]
    pub fn predict_proba_row(&self, row_bins: &[u32]) -> f64 {
        let s = self.predict_row(row_bins);
        match self.loss {
            Loss::Squared => s,
            Loss::Logistic => 1.0 / (1.0 + (-s).exp()),
        }
    }

    /// Hand-rolled serialization (no serde): the [`model_file`] container header — magic
    /// `BSM1`, version, total length — then tree count, each tree ([`TreeNode::to_bytes`]),
    /// then `learning_rate`/`base_score` (f64 LE) and a 1-byte `loss` tag. The trees ARE the
    /// model (this file's own words above), so this is the whole model — nothing else to save.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        model_file::write_header(&mut out);
        out.extend_from_slice(&(self.trees.len() as u32).to_le_bytes());
        for t in &self.trees {
            t.to_bytes(&mut out);
        }
        out.extend_from_slice(&self.learning_rate.to_le_bytes());
        out.extend_from_slice(&self.base_score.to_le_bytes());
        out.push(match self.loss {
            Loss::Squared => 0,
            Loss::Logistic => 1,
        });
        model_file::patch_length(&mut out);
        out
    }

    /// Read a [`GbmModel`] written by [`Self::to_bytes`]. Every field goes through the checked
    /// [`model_file::Reader`], so a truncated, damaged or foreign byte string comes back as a
    /// [`ModelFileError`] instead of a panic.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelFileError> {
        let mut r = model_file::open(bytes)?;
        let n = r.u32()?;
        let mut trees = Vec::new();
        for _ in 0..n {
            trees.push(TreeNode::from_bytes(&mut r)?);
        }
        let learning_rate = r.f64()?;
        let base_score = r.f64()?;
        let loss_at = r.pos();
        let loss = match r.u8()? {
            0 => Loss::Squared,
            1 => Loss::Logistic,
            other => {
                return Err(ModelFileError::InvalidTag {
                    offset: loss_at,
                    value: other,
                });
            }
        };
        r.finish()?;
        Ok(GbmModel {
            trees,
            learning_rate,
            base_score,
            loss,
        })
    }
}

/// One boosting round's state evolution, `SpinorLoop`-shaped: `preds_t = U(preds_{t-1})` where
/// `U` fits a fresh tree to the current residual and adds its `learning_rate`-scaled forward pass.
/// Recursion on `rounds_left`, not a `for` loop — `SpinorLoop.AffineStep`'s state-evolution
/// pattern (`Substrate/StationaryPhase/SpinorLoop.lean §1-2`), stated honestly: this recurrence's
/// per-step operator `U` is DATA-ADAPTIVE (`tree_t` is refit from `preds_{t-1}` itself every round,
/// not a fixed `(A, B)`), so it is *not* a constant recurrence and does **not** collapse to
/// `SpinorLoop`'s closed form `B/(1-A)` — an honest boundary, not an evasion: gradient boosting is
/// a genuine adaptive recurrence, unlike an affine loop with fixed coefficients. What transfers is
/// the *shape*: state evolution as explicit recursive composition, never an imperative counter.
///
/// The prediction update itself (`preds_{t-1} + lr · tree.predict(row)`, over every row) is the
/// disjoint-per-row parallel map (`Web.pmapAt`) — a `.map` fold, not a sequential loop, since every
/// row's update is independent of every other row's.
/// The loss boosting minimizes — determines each round's `(grad, hess)` from `(pred, y)`, and how
/// a trained model's raw score becomes a prediction ([`GbmModel::predict_proba_row`]). Everything
/// downstream of `(grad, hess)` — the histogram fold, [`LeafStat::value`]/[`value_l1`], the split
/// gain, `TrainingCollapse.newton_step_lands` — is loss-agnostic in the proof (grad/hess are just
/// its inputs), so a new loss needs no new closed form, only a new `(grad, hess)` map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loss {
    /// `grad = pred - y`, `hess = 1` — boost's original Newton statistics. Correct for
    /// regression; usable but uncalibrated for 0/1 targets (`pred` is not a probability).
    Squared,
    /// `grad = sigmoid(pred) - y`, `hess = p(1-p)` — binomial deviance's Newton step, what
    /// XGBoost/LightGBM/CatBoost default to for binary classification. `pred` is the LOGIT
    /// (raw score) throughout training; [`GbmModel::predict_proba_row`] applies the sigmoid once,
    /// at read time.
    Logistic,
}

impl Loss {
    /// The round-0 constant prediction: the mean for squared error, the mean's LOG-ODDS for
    /// logistic (so round 0 already sits at the calibrated logit, not the raw probability).
    fn base_score(self, y: &[f64]) -> f64 {
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        match self {
            Loss::Squared => mean,
            Loss::Logistic => {
                let p = mean.clamp(1e-6, 1.0 - 1e-6);
                (p / (1.0 - p)).ln()
            }
        }
    }

    /// One row's `(grad, hess)` at the current raw score `pred` against target `y`.
    #[inline]
    fn grad_hess(self, pred: f64, y: f64) -> (f64, f64) {
        match self {
            Loss::Squared => (pred - y, 1.0),
            Loss::Logistic => {
                let p = 1.0 / (1.0 + (-pred).exp());
                (p - y, (p * (1.0 - p)).max(1e-6))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn boost_round(
    feature_bins: &[Vec<u32>],
    y: &[f64],
    preds: Vec<f64>,
    trees: Vec<TreeNode>,
    rounds_left: u32,
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
    learning_rate: f64,
    all_rows: &[u32],
    loss: Loss,
) -> Vec<TreeNode> {
    if rounds_left == 0 {
        return trees;
    }

    let (grad, hess): (Vec<f64>, Vec<f64>) = preds
        .iter()
        .zip(y)
        .map(|(&p, &yi)| loss.grad_hess(p, yi))
        .unzip();
    let tree = grow_tree(
        feature_bins,
        &grad,
        &hess,
        all_rows,
        n_bins,
        lambda,
        alpha,
        max_depth,
        min_rows_leaf,
    );

    let next_preds: Vec<f64> = preds
        .iter()
        .enumerate()
        .map(|(r, &p)| {
            let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
            p + learning_rate * tree.predict(&row_bins)
        })
        .collect();

    let next_trees: Vec<TreeNode> = trees.into_iter().chain(std::iter::once(tree)).collect();

    boost_round(
        feature_bins,
        y,
        next_preds,
        next_trees,
        rounds_left - 1,
        n_bins,
        lambda,
        alpha,
        max_depth,
        min_rows_leaf,
        learning_rate,
        all_rows,
        loss,
    )
}

/// Train a gradient-boosted ensemble under the given [`Loss`]: `n_rounds` trees, each fit to the
/// current round's `(grad, hess)` (squared-error or logistic — [`Loss::grad_hess`]) — the state
/// evolution recursion of [`boost_round`], expressed over [`grow_tree`] instead of three
/// hand-rolled tree-growers. `alpha=0.0` is the pure-L2 case ([`LeafStat::value_l1`]'s own
/// identity with [`LeafStat::value`] at that point).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn train_gbm(
    feature_bins: &[Vec<u32>],
    y: &[f64],
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
    n_rounds: u32,
    learning_rate: f64,
    loss: Loss,
) -> GbmModel {
    let n_rows = y.len();
    let base_score = loss.base_score(y);
    let preds = vec![base_score; n_rows];
    let all_rows: Vec<u32> = (0..n_rows as u32).collect();
    let trees = boost_round(
        feature_bins,
        y,
        preds,
        Vec::new(),
        n_rounds,
        n_bins,
        lambda,
        alpha,
        max_depth,
        min_rows_leaf,
        learning_rate,
        &all_rows,
        loss,
    );
    GbmModel {
        trees,
        learning_rate,
        base_score,
        loss,
    }
}

// ═══════════════════════════════════════════════════════════════════
// Multiclass (softmax) — "free" in the sense [`Loss`]'s own doc already claims: everything
// downstream of `(grad, hess)` is loss-agnostic in the proof, so K-class softmax needs no new
// histogram, split, or tree-growth mechanism — only a new `(grad, hess)` map, run once per class
// per round through the SAME [`grow_tree`] this file already has. Kept fully additive (a sibling
// type, not a change to [`GbmModel`]/[`Loss`]/[`train_gbm`]): the existing squared/logistic path,
// and every crate downstream of it (`boostfold-py`), is untouched byte-for-byte.
// ═══════════════════════════════════════════════════════════════════

/// A trained K-class softmax ensemble: `n_classes` independent tree sequences (one per class,
/// [`GbmModel::trees`]'s shape repeated K times), boosted together each round from the SAME
/// shared softmax `(grad, hess)` — XGBoost's own multiclass mechanism (`multi:softmax`/
/// `multi:softprob`): a diagonal Hessian approximation, `hess_k = p_k(1-p_k)`, not the full
/// cross-class Hessian (which XGBoost also does not use, for the same closed-form-per-leaf reason
/// [`LeafStat::value`] exists: a diagonal Newton step keeps the leaf value a plain division).
#[derive(Clone, Debug)]
pub struct MulticlassGbmModel {
    /// `trees[k]` is class `k`'s boosting rounds, in round order.
    pub trees: Vec<Vec<TreeNode>>,
    /// The shrinkage applied to every tree's contribution (shared across classes, as in XGBoost).
    pub learning_rate: f64,
    /// Each class's round-0 constant raw score — the log of its empirical prior probability
    /// (softmax's own base rate, the K-class generalization of [`Loss::Logistic`]'s log-odds).
    pub base_scores: Vec<f64>,
}

/// Softmax over one row's K raw scores — numerically stabilized by subtracting the row max
/// (standard practice; the max-subtraction cancels in the ratio, `HashTrinity`'s own `tMax`-then-
/// normalize shape applied to probabilities rather than split gains).
#[must_use]
fn softmax(scores: &[f64]) -> Vec<f64> {
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.iter().map(|&e| e / sum).collect()
}

/// Reuse the owned score buffer as the probability output. Arithmetic and
/// reduction order exactly match `softmax`; no approximation or change to
/// fitted trees, logits, calibration or ordering.
fn softmax_owned(mut scores: Vec<f64>) -> Vec<f64> {
    let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for score in &mut scores {
        *score = (*score - m).exp();
    }
    let sum: f64 = scores.iter().sum();
    for probability in &mut scores {
        *probability /= sum;
    }
    scores
}

impl MulticlassGbmModel {
    /// One row's K raw (pre-softmax) scores: `base_scores[k] + learning_rate * Σ_rounds trees[k].predict(row)`.
    #[must_use]
    pub fn predict_row(&self, row_bins: &[u32]) -> Vec<f64> {
        self.base_scores
            .iter()
            .zip(&self.trees)
            .map(|(&base, class_trees)| {
                base + self.learning_rate
                    * class_trees.iter().map(|t| t.predict(row_bins)).sum::<f64>()
            })
            .collect()
    }

    /// The calibrated per-class probability distribution — [`predict_row`](Self::predict_row)
    /// through [`softmax`].
    #[must_use]
    pub fn predict_proba_row(&self, row_bins: &[u32]) -> Vec<f64> {
        softmax_owned(self.predict_row(row_bins))
    }

    /// Hand-rolled serialization, [`GbmModel::to_bytes`]'s own shape repeated per class under
    /// the same [`model_file`] container header: class count, then each class's tree count and
    /// trees, then `learning_rate` and each class's `base_score`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        model_file::write_header(&mut out);
        out.extend_from_slice(&(self.trees.len() as u32).to_le_bytes());
        for class_trees in &self.trees {
            out.extend_from_slice(&(class_trees.len() as u32).to_le_bytes());
            for t in class_trees {
                t.to_bytes(&mut out);
            }
        }
        out.extend_from_slice(&self.learning_rate.to_le_bytes());
        for &b in &self.base_scores {
            out.extend_from_slice(&b.to_le_bytes());
        }
        model_file::patch_length(&mut out);
        out
    }

    /// Read a [`MulticlassGbmModel`] written by [`Self::to_bytes`]. Every field goes through
    /// the checked [`model_file::Reader`]; the per-class `base_score`s are read one at a time,
    /// with no `n_classes * 8` arithmetic on file-supplied counts, so a truncated, damaged or
    /// foreign byte string is a [`ModelFileError`], never a panic.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelFileError> {
        let mut r = model_file::open(bytes)?;
        let n_classes = r.u32()?;
        let mut trees = Vec::new();
        for _ in 0..n_classes {
            let n_trees = r.u32()?;
            let mut class_trees = Vec::new();
            for _ in 0..n_trees {
                class_trees.push(TreeNode::from_bytes(&mut r)?);
            }
            trees.push(class_trees);
        }
        let learning_rate = r.f64()?;
        let mut base_scores = Vec::new();
        for _ in 0..n_classes {
            base_scores.push(r.f64()?);
        }
        r.finish()?;
        Ok(MulticlassGbmModel {
            trees,
            learning_rate,
            base_scores,
        })
    }
}

/// Train a K-class softmax ensemble. `y_class[i]` is row `i`'s class id, `0..n_classes`.
/// `n_rounds` rounds, each producing `n_classes` trees (one [`grow_tree`] call per class, sharing
/// this round's softmax probabilities) — the direct multiclass generalization of [`train_gbm`],
/// reusing every closed form that file already has.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn train_gbm_multiclass(
    feature_bins: &[Vec<u32>],
    y_class: &[u32],
    n_classes: usize,
    n_bins: u32,
    lambda: f64,
    alpha: f64,
    max_depth: u32,
    min_rows_leaf: usize,
    n_rounds: u32,
    learning_rate: f64,
) -> MulticlassGbmModel {
    let n_rows = y_class.len();
    let all_rows: Vec<u32> = (0..n_rows as u32).collect();

    // Round-0 base score per class: the log of its empirical prior (softmax's log-odds analogue).
    let mut counts = vec![0.0f64; n_classes];
    for &c in y_class {
        counts[c as usize] += 1.0;
    }
    let base_scores: Vec<f64> = counts
        .iter()
        .map(|&c| ((c / n_rows as f64).clamp(1e-6, 1.0 - 1e-6)).ln())
        .collect();

    let mut preds: Vec<Vec<f64>> = (0..n_rows).map(|_| base_scores.clone()).collect();
    let mut trees: Vec<Vec<TreeNode>> = vec![Vec::new(); n_classes];

    for _ in 0..n_rounds {
        let probs: Vec<Vec<f64>> = preds.iter().map(|row_scores| softmax(row_scores)).collect();

        for k in 0..n_classes {
            let grad: Vec<f64> = (0..n_rows)
                .map(|i| probs[i][k] - if y_class[i] as usize == k { 1.0 } else { 0.0 })
                .collect();
            let hess: Vec<f64> = (0..n_rows)
                .map(|i| (probs[i][k] * (1.0 - probs[i][k])).max(1e-6))
                .collect();

            let tree = grow_tree(
                feature_bins,
                &grad,
                &hess,
                &all_rows,
                n_bins,
                lambda,
                alpha,
                max_depth,
                min_rows_leaf,
            );

            for i in 0..n_rows {
                let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[i]).collect();
                preds[i][k] += learning_rate * tree.predict(&row_bins);
            }
            trees[k].push(tree);
        }
    }

    MulticlassGbmModel {
        trees,
        learning_rate,
        base_scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_matches_direct_sum() {
        let rows = [(1.0, 2.0), (-0.5, 1.0), (3.0, 0.5)];
        let stat = fold_leaf(rows);
        assert_eq!(stat.grad, 1.0 - 0.5 + 3.0);
        assert_eq!(stat.hess, 2.0 + 1.0 + 0.5);
    }

    #[test]
    fn leaf_value_is_the_newton_step() {
        // Squared-error loss on a single example y=3, pred=0: grad = pred - y = -3, hess = 1.
        let stat = fold_leaf([(-3.0, 1.0)]);
        let lambda = 1.0;
        // -grad / (hess + lambda) = 3 / 2 = 1.5 — the closed-form Newton step.
        assert!((stat.value(lambda) - 1.5).abs() < 1e-12);
    }

    #[test]
    fn logistic_grad_hess_matches_binomial_deviance() {
        // pred=0 (logit) -> p=0.5. y=1: grad = 0.5-1 = -0.5, hess = 0.5*0.5 = 0.25.
        let (g, h) = Loss::Logistic.grad_hess(0.0, 1.0);
        assert!((g - (-0.5)).abs() < 1e-12);
        assert!((h - 0.25).abs() < 1e-12);
        // y=0 at the same pred: grad flips sign, hess unchanged (symmetric around p=0.5).
        let (g0, h0) = Loss::Logistic.grad_hess(0.0, 0.0);
        assert!((g0 - 0.5).abs() < 1e-12);
        assert!((h0 - 0.25).abs() < 1e-12);
    }

    #[test]
    fn logistic_base_score_is_the_log_odds() {
        // mean(y) = 0.75 -> log-odds = ln(0.75/0.25) = ln(3).
        let y = vec![1.0, 1.0, 1.0, 0.0];
        let b = Loss::Logistic.base_score(&y);
        assert!((b - 3.0f64.ln()).abs() < 1e-9);
    }

    #[test]
    fn logistic_boosting_separates_and_calibrates() {
        // Two well-separated clusters on one feature's bin id — a single stump should nail this.
        let feature_bins: Vec<Vec<u32>> = vec![vec![0, 0, 0, 0, 1, 1, 1, 1]];
        let y = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let model = train_gbm(
            &feature_bins,
            &y,
            2,
            1.0,
            0.0,
            3,
            1,
            20,
            0.3,
            Loss::Logistic,
        );
        for r in 0..y.len() {
            let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
            let p = model.predict_proba_row(&row_bins);
            assert!(
                (0.0..=1.0).contains(&p),
                "predict_proba_row must stay in [0,1], got {p}"
            );
            let predicted_class = f64::from(p >= 0.5);
            assert_eq!(predicted_class, y[r], "row {r}: p={p} y={}", y[r]);
        }
    }

    #[test]
    fn stage_removal_is_exact() {
        let rest = fold_leaf([(1.0, 2.0), (-4.0, 3.0)]);
        let flaw = fold_leaf([(0.5, 1.0), (2.0, 0.5)]);
        let combined = rest + flaw;
        let recovered = combined - flaw;
        assert_eq!(recovered, rest);
    }

    #[test]
    fn order_free_fold() {
        let rows = [(1.0, 2.0), (-0.5, 1.0), (3.0, 0.5), (-2.0, 4.0)];
        let forward = fold_leaf(rows);
        let mut reversed = rows;
        reversed.reverse();
        let backward = fold_leaf(reversed);
        assert_eq!(forward, backward);
    }

    #[test]
    fn histogram_matches_grouped_fold() {
        let bin_ids = [0u32, 1, 0, 2, 1, 0];
        let grad = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0];
        let hess = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let hist = histogram(&bin_ids, &grad, &hess, 3);
        let bins = dense_bins(&hist, 3);
        // Bin 0: rows 0, 2, 5 -> grad 1.0 + 0.5 + 2.0 = 3.5
        assert!((bins[0].grad - 3.5).abs() < 1e-12);
        assert!((bins[0].hess - 3.0).abs() < 1e-12);
        // Bin 1: rows 1, 4 -> grad -2.0 + -1.0 = -3.0
        assert!((bins[1].grad - (-3.0)).abs() < 1e-12);
        // Bin 2: row 3 -> grad 3.0
        assert!((bins[2].grad - 3.0).abs() < 1e-12);
    }

    #[test]
    fn best_split_finds_the_separable_cut() {
        // Bin 0-1 has all-negative gradient (should push predictions down), bin 2-3 all-positive:
        // the best split must land between bin 1 and bin 2.
        let bins = vec![
            LeafStat {
                grad: -4.0,
                hess: 2.0,
            },
            LeafStat {
                grad: -3.0,
                hess: 2.0,
            },
            LeafStat {
                grad: 4.0,
                hess: 2.0,
            },
            LeafStat {
                grad: 3.0,
                hess: 2.0,
            },
        ];
        let (split_at, gain) = best_split(&bins, 1.0).unwrap();
        assert_eq!(split_at, 1); // cut after bin index 1: {0,1} | {2,3}
        assert!(gain > 0.0);
    }

    #[test]
    fn oblivious_key_is_stable_and_distinct() {
        let a = oblivious_key(&[true, false, true]);
        let b = oblivious_key(&[true, false, true]);
        let c = oblivious_key(&[false, false, true]);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn value_l1_matches_value_at_alpha_zero() {
        let stat = LeafStat {
            grad: -7.0,
            hess: 3.0,
        };
        assert!((stat.value_l1(1.0, 0.0) - stat.value(1.0)).abs() < 1e-12);
    }

    #[test]
    fn value_l1_soft_thresholds() {
        // grad within [-alpha, alpha]: the leaf collapses to exactly 0 (the threshold kills it).
        let inside = LeafStat {
            grad: 0.5,
            hess: 2.0,
        };
        assert_eq!(inside.value_l1(1.0, 1.0), 0.0);
        // grad beyond the threshold: exactly the shrunk Newton step, not the raw one.
        let outside = LeafStat {
            grad: -5.0,
            hess: 2.0,
        };
        let raw = outside.value(1.0); // -(-5)/(2+1) = 5/3
        let l1 = outside.value_l1(1.0, 1.0); // -(-5+1)/(2+1) = 4/3
        assert!(
            l1 < raw,
            "L1 should shrink the leaf toward zero: l1={l1} raw={raw}"
        );
        assert!((l1 - (4.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn categorical_target_stat_reduces_to_mean_at_a_zero() {
        // No shrinkage (a=0): the target statistic is exactly the raw mean.
        let stat = categorical_target_stat(9.0, 3.0, 100.0, 0.0);
        assert!((stat - 3.0).abs() < 1e-12);
    }

    #[test]
    fn categorical_target_stat_shrinks_toward_prior() {
        // A single observation of 10, prior 0, strong shrinkage: pulled well below the raw value.
        let raw_mean = categorical_target_stat(10.0, 1.0, 0.0, 0.0);
        let shrunk = categorical_target_stat(10.0, 1.0, 0.0, 9.0);
        assert_eq!(raw_mean, 10.0);
        assert!((shrunk - 1.0).abs() < 1e-12); // (10 + 0*9)/(1+9) = 1.0
        assert!(shrunk < raw_mean);
    }

    #[test]
    fn remap_categorical_bins_orders_categories_by_target_stat() {
        // Three categories: 0 has strongly negative grad (low target), 1 near zero, 2 strongly
        // positive (high target). The remap must assign ranks 0,1,2 in that order.
        let categories = vec![0u32, 1, 2, 0, 1, 2];
        let grad = vec![-10.0, 0.0, 10.0, -10.0, 0.0, 10.0];
        let hess = vec![1.0; 6];
        let remapped = remap_categorical_bins(&categories, &grad, &hess, 0.0, 0.0);
        // category 0 (very negative grad -> high target, since target ~ -grad) should rank highest,
        // category 2 (very positive grad -> low target) should rank lowest.
        assert_eq!(remapped[0], remapped[3]); // both category-0 rows get the same rank
        assert_eq!(remapped[1], remapped[4]);
        assert_eq!(remapped[2], remapped[5]);
        assert!(remapped[2] < remapped[1]);
        assert!(remapped[1] < remapped[0]);
    }

    #[test]
    fn best_split_with_missing_matches_best_split_when_missing_is_identity() {
        let bins = vec![
            LeafStat {
                grad: -4.0,
                hess: 2.0,
            },
            LeafStat {
                grad: -3.0,
                hess: 2.0,
            },
            LeafStat {
                grad: 4.0,
                hess: 2.0,
            },
            LeafStat {
                grad: 3.0,
                hess: 2.0,
            },
        ];
        let (split_at, gain) = best_split(&bins, 1.0).unwrap();
        let (split_at_m, _, gain_m) =
            best_split_with_missing(&bins, LeafStat::identity(), 1.0, 0.0).unwrap();
        assert_eq!(split_at, split_at_m);
        assert!((gain - gain_m).abs() < 1e-9);
    }

    #[test]
    fn best_split_with_missing_picks_the_better_routing() {
        // Two clean bins, separable; a heavy missing-value mass whose own gradient strongly
        // favors joining the right (positive) side. The router must find `missing_goes_left=false`.
        let bins = vec![
            LeafStat {
                grad: -10.0,
                hess: 5.0,
            },
            LeafStat {
                grad: 10.0,
                hess: 5.0,
            },
        ];
        let missing = LeafStat {
            grad: 8.0,
            hess: 4.0,
        }; // strongly positive, belongs with the right
        let (_, missing_left, _) = best_split_with_missing(&bins, missing, 1.0, 0.0).unwrap();
        assert!(
            !missing_left,
            "missing should route right, its gradient matches the right leaf"
        );
    }

    #[test]
    fn grow_tree_finds_the_separable_split() {
        // Feature 0 perfectly separates negative-gradient rows (bin 0) from positive (bin 1);
        // feature 1 is pure noise (same bin for every row, so it can never win). The tree must
        // split on feature 0, and each side's leaf value must be that side's own Newton step.
        let feature_bins: Vec<Vec<u32>> = vec![vec![0, 0, 1, 1], vec![0, 0, 0, 0]];
        let grad = vec![-4.0, -3.0, 4.0, 3.0];
        let hess = vec![2.0, 2.0, 2.0, 2.0];
        let rows: Vec<u32> = (0..4).collect();
        let tree = grow_tree(&feature_bins, &grad, &hess, &rows, 2, 1.0, 0.0, 4, 1);

        let TreeNode::Split {
            feature,
            bin,
            left,
            right,
            ..
        } = &tree
        else {
            panic!("expected a split, got a leaf: {tree:?}")
        };
        assert_eq!(*feature, 0);
        assert_eq!(*bin, 0);

        let left_stat = LeafStat {
            grad: -4.0 - 3.0,
            hess: 4.0,
        };
        let right_stat = LeafStat {
            grad: 4.0 + 3.0,
            hess: 4.0,
        };
        assert!((left.predict(&[0, 0]) - left_stat.value(1.0)).abs() < 1e-12);
        assert!((right.predict(&[1, 0]) - right_stat.value(1.0)).abs() < 1e-12);
    }

    #[test]
    fn grow_tree_respects_max_depth() {
        let feature_bins: Vec<Vec<u32>> = vec![vec![0, 0, 1, 1]];
        let grad = vec![-4.0, -3.0, 4.0, 3.0];
        let hess = vec![2.0, 2.0, 2.0, 2.0];
        let rows: Vec<u32> = (0..4).collect();
        let stump = grow_tree(&feature_bins, &grad, &hess, &rows, 2, 1.0, 0.0, 0, 1);
        assert_eq!(stump.depth(), 0); // max_depth=0 must return a bare leaf, no split at all
    }

    #[test]
    fn train_gbm_reduces_residual_every_round() {
        // A dataset with real signal: y depends on feature 0's bin exactly.
        let feature_bins: Vec<Vec<u32>> = vec![
            vec![0, 0, 0, 1, 1, 1, 2, 2, 2],
            vec![0, 1, 2, 0, 1, 2, 0, 1, 2], // pure noise column
        ];
        let y = vec![1.0, 1.2, 0.8, 5.0, 5.1, 4.9, 9.0, 9.2, 8.8];
        let n_bins = 3;

        let mse = |preds: &[f64]| -> f64 {
            preds
                .iter()
                .zip(&y)
                .map(|(&p, &yi)| (p - yi).powi(2))
                .sum::<f64>()
                / y.len() as f64
        };

        let model = train_gbm(
            &feature_bins,
            &y,
            n_bins,
            1.0,
            0.0,
            3,
            1,
            5,
            0.5,
            Loss::Squared,
        );
        assert_eq!(model.trees.len(), 5);

        let preds: Vec<f64> = (0..y.len())
            .map(|r| {
                let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
                model.predict_row(&row_bins)
            })
            .collect();

        let base_mse = mse(&vec![model.base_score; y.len()]);
        let trained_mse = mse(&preds);
        assert!(
            trained_mse < base_mse * 0.1,
            "boosting should sharply reduce residual on a separable signal: base={base_mse}, trained={trained_mse}"
        );
    }

    #[test]
    fn flatten_matches_boxed_predict() {
        let feature_bins: Vec<Vec<u32>> = vec![
            vec![0, 0, 0, 1, 1, 1, 2, 2, 2],
            vec![0, 1, 2, 0, 1, 2, 0, 1, 2],
        ];
        let y = vec![1.0, 1.2, 0.8, 5.0, 5.1, 4.9, 9.0, 9.2, 8.8];
        let model = train_gbm(&feature_bins, &y, 3, 1.0, 0.0, 3, 1, 5, 0.5, Loss::Squared);

        // Every tree's boxed predict must agree with its own flatten()'s predict, node for node.
        for tree in &model.trees {
            let flat = tree.flatten();
            for r in 0..y.len() {
                let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
                assert_eq!(tree.predict(&row_bins), flat.predict(&row_bins));
            }
        }

        // The whole ensemble's flatten() must agree with GbmModel::predict_row, bit-exact.
        let ensemble = model.flatten();
        assert_eq!(ensemble.tree_offset.len(), model.trees.len());
        for r in 0..y.len() {
            let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
            assert_eq!(
                model.predict_row(&row_bins),
                ensemble.predict_row(&row_bins)
            );
        }
    }

    /// The naive-sort reference `quantile_bin` replaces — same edges-then-partition_point shape,
    /// used only to check correctness, never for speed.
    fn quantile_bin_naive_sort(col: &[f64], n_bins: u32) -> Vec<u32> {
        let mut sorted: Vec<f64> = col.iter().copied().filter(|v| !v.is_nan()).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = sorted.len();
        let mut edges = Vec::with_capacity(n_bins as usize - 1);
        for i in 1..n_bins as usize {
            let idx = (i * n) / n_bins as usize;
            edges.push(sorted[idx.min(n - 1)]);
        }
        col.iter()
            .map(|&v| {
                if v.is_nan() {
                    MISSING_BIN
                } else {
                    edges.partition_point(|&e| e < v) as u32
                }
            })
            .collect()
    }

    #[test]
    fn quantile_bin_matches_naive_sort_bin_counts() {
        // Not bit-exact edges (closed-form interpolates within a coarse bucket, the naive sort
        // doesn't) — but every bin's ROW COUNT must match closely: both are computing the same
        // n_bins-way equal-frequency partition of the same data.
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as i64 as f64) / (i64::MAX as f64) * 1000.0
        };
        let col: Vec<f64> = (0..5000).map(|_| next()).collect();
        let n_bins = 16;
        let closed = quantile_bin(&col, n_bins);
        let naive = quantile_bin_naive_sort(&col, n_bins);
        for b in 0..n_bins {
            let closed_count = closed.iter().filter(|&&x| x == b).count();
            let naive_count = naive.iter().filter(|&&x| x == b).count();
            let diff = (closed_count as i64 - naive_count as i64).abs();
            assert!(
                diff <= (col.len() as i64 / n_bins as i64) / 4 + 2,
                "bin {b}: closed={closed_count} naive={naive_count} diverge too much"
            );
        }
    }

    #[test]
    fn quantile_bin_routes_nan_to_missing() {
        let col = vec![1.0, 2.0, f64::NAN, 4.0, f64::NAN, 6.0];
        let bins = quantile_bin(&col, 4);
        assert_eq!(bins[2], MISSING_BIN);
        assert_eq!(bins[4], MISSING_BIN);
        assert_ne!(bins[0], MISSING_BIN);
    }

    #[test]
    fn quantile_bin_all_nan_column_is_all_missing() {
        let col = vec![f64::NAN; 10];
        let bins = quantile_bin(&col, 4);
        assert!(bins.iter().all(|&b| b == MISSING_BIN));
    }

    #[test]
    fn bin_dataset_parallel_matches_sequential() {
        let mut seed: u64 = 0xDEAD_BEEF_CAFE_F00D;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as i64 as f64) / (i64::MAX as f64) * 500.0
        };
        let columns: Vec<Vec<f64>> = (0..12)
            .map(|_| (0..2000).map(|_| next()).collect())
            .collect();
        let n_bins = 32;
        let sequential: Vec<Vec<u32>> = columns
            .iter()
            .map(|col| quantile_bin(col, n_bins))
            .collect();
        let parallel = bin_dataset_parallel(&columns, n_bins);
        assert_eq!(sequential, parallel);
    }

    #[test]
    fn train_gbm_from_raw_reduces_residual_on_separable_signal() {
        // Real raw floats, not pre-binned ids: three well-separated clusters on feature 0,
        // feature 1 pure noise. The whole pipeline (bin -> grow -> boost) must sharply reduce MSE.
        let feature_0: Vec<f64> = vec![0.1, 0.2, 0.15, 5.0, 5.1, 4.9, 9.9, 10.0, 10.1];
        let feature_1: Vec<f64> = vec![3.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0];
        let raw_columns = vec![feature_0, feature_1];
        let y = vec![1.0, 1.2, 0.8, 5.0, 5.1, 4.9, 9.0, 9.2, 8.8];

        let mse = |preds: &[f64]| -> f64 {
            preds
                .iter()
                .zip(&y)
                .map(|(&p, &yi)| (p - yi).powi(2))
                .sum::<f64>()
                / y.len() as f64
        };

        // train_gbm_from_raw takes raw_columns by value (it drops its own copy right after
        // binning); this test still needs the columns afterward to bin the SAME rows for
        // prediction, so it passes a clone in.
        let model = train_gbm_from_raw(
            raw_columns.clone(),
            &y,
            8,
            1.0,
            0.0,
            3,
            1,
            8,
            0.5,
            Loss::Squared,
        );
        let feature_bins = bin_dataset_parallel(&raw_columns, 8);
        let preds: Vec<f64> = (0..y.len())
            .map(|r| {
                let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
                model.predict_row(&row_bins)
            })
            .collect();

        let base_mse = mse(&vec![model.base_score; y.len()]);
        let trained_mse = mse(&preds);
        assert!(
            trained_mse < base_mse * 0.1,
            "train_gbm_from_raw should sharply reduce residual: base={base_mse}, trained={trained_mse}"
        );
    }

    #[test]
    fn gbm_model_round_trips_through_bytes() {
        let feature_0: Vec<f64> = vec![0.1, 0.2, 0.15, 5.0, 5.1, 4.9, 9.9, 10.0, 10.1];
        let y: Vec<f64> = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let cols = vec![feature_0];
        let model =
            train_gbm_from_raw(cols.clone(), &y, 8, 1.0, 0.0, 3, 1, 10, 0.3, Loss::Logistic);
        let bytes = model.to_bytes();
        let model2 = GbmModel::from_bytes(&bytes).unwrap();

        let bins = bin_dataset_parallel(&cols, 8);
        for r in 0..y.len() {
            let row_bins: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            assert_eq!(
                model.predict_proba_row(&row_bins),
                model2.predict_proba_row(&row_bins)
            );
        }
        assert_eq!(model.learning_rate, model2.learning_rate);
        assert_eq!(model.base_score, model2.base_score);
        assert_eq!(model.loss, model2.loss);
        assert_eq!(model.trees.len(), model2.trees.len());
    }

    #[test]
    fn train_gbm_multiclass_separates_three_well_separated_clusters() {
        // Three classes, one numeric feature, clusters far apart — should be trivially separable.
        let feature_0: Vec<f64> = vec![0.0, 0.1, -0.1, 5.0, 5.1, 4.9, 10.0, 10.1, 9.9];
        let y_class: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2];
        let cols = vec![feature_0];
        let bins = bin_dataset_parallel(&cols, 16);
        let model = train_gbm_multiclass(&bins, &y_class, 3, 16, 1.0, 0.0, 3, 1, 20, 0.3);

        for (r, &c) in y_class.iter().enumerate() {
            let row_bins: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            let proba = model.predict_proba_row(&row_bins);
            assert_eq!(proba.len(), 3);
            let sum: f64 = proba.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-9,
                "probabilities must sum to 1, got {sum}"
            );
            let argmax = proba
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(
                argmax, c as usize,
                "row {r}: expected class {c}, got {argmax} ({proba:?})"
            );
        }
    }

    #[test]
    fn multiclass_gbm_model_round_trips_through_bytes() {
        let feature_0: Vec<f64> = vec![0.0, 0.1, -0.1, 5.0, 5.1, 4.9, 10.0, 10.1, 9.9];
        let y_class: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2];
        let cols = vec![feature_0];
        let bins = bin_dataset_parallel(&cols, 16);
        let model = train_gbm_multiclass(&bins, &y_class, 3, 16, 1.0, 0.0, 3, 1, 10, 0.3);

        let bytes = model.to_bytes();
        let model2 = MulticlassGbmModel::from_bytes(&bytes).unwrap();

        for r in 0..y_class.len() {
            let row_bins: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            assert_eq!(
                model.predict_proba_row(&row_bins),
                model2.predict_proba_row(&row_bins)
            );
        }
        assert_eq!(model.learning_rate, model2.learning_rate);
        assert_eq!(model.base_scores, model2.base_scores);
        assert_eq!(model.trees.len(), model2.trees.len());
    }

    // ── model file container: behavior and edges ─────────────────────────────────────

    /// One stump: two leaves, so the file is small enough to prefix-test at every length.
    fn tiny_model() -> GbmModel {
        GbmModel {
            trees: vec![TreeNode::Split {
                feature: 0,
                bin: 1,
                missing_goes_left: true,
                left: Box::new(TreeNode::Leaf { value: 0.25 }),
                right: Box::new(TreeNode::Leaf { value: -1.5 }),
            }],
            learning_rate: 0.3,
            base_score: 0.1,
            loss: Loss::Logistic,
        }
    }

    /// Two classes, one and two trees — the smallest multiclass file that exercises the
    /// per-class counts.
    fn tiny_multiclass() -> MulticlassGbmModel {
        MulticlassGbmModel {
            trees: vec![
                vec![TreeNode::Leaf { value: 0.5 }],
                vec![
                    TreeNode::Leaf { value: -0.5 },
                    TreeNode::Leaf { value: 2.0 },
                ],
            ],
            learning_rate: 0.2,
            base_scores: vec![0.1, 0.2],
        }
    }

    /// A copy of `bytes` with one run of bytes replaced at `at`.
    fn patched(bytes: &[u8], at: usize, with: &[u8]) -> Vec<u8> {
        let mut out = bytes.to_vec();
        out[at..at + with.len()].copy_from_slice(with);
        out
    }

    /// A `u64` little-endian literal, for header patches in the tests.
    fn le_u64(v: u64) -> [u8; 8] {
        v.to_le_bytes()
    }

    #[test]
    fn files_carry_the_container_header() {
        let bytes = tiny_model().to_bytes();
        assert_eq!(&bytes[0..4], b"BSM1");
        assert_eq!(&bytes[4..8], &1u32.to_le_bytes());
        assert_eq!(&bytes[8..16], &(bytes.len() as u64).to_le_bytes());
    }

    #[test]
    fn every_prefix_of_a_valid_file_is_an_error_never_a_panic() {
        let bytes = tiny_model().to_bytes();
        assert!(bytes.len() > 16);
        for len in 0..bytes.len() {
            let got = GbmModel::from_bytes(&bytes[..len]);
            assert!(
                got.is_err(),
                "GbmModel prefix of length {len} parsed as a model"
            );
        }

        let bytes = tiny_multiclass().to_bytes();
        for len in 0..bytes.len() {
            let got = MulticlassGbmModel::from_bytes(&bytes[..len]);
            assert!(
                got.is_err(),
                "MulticlassGbmModel prefix of length {len} parsed as a model"
            );
        }
    }

    /// xorshift64*: a seeded pseudo-random source, so the test is deterministic with no new
    /// dependency.
    fn xorshift64(state: &mut u64) -> u64 {
        let x = *state;
        let x = x ^ (x << 13);
        let x = x ^ (x >> 7);
        let x = x ^ (x << 17);
        *state = x;
        x
    }

    fn random_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed | 1;
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            out.extend_from_slice(&xorshift64(&mut state).to_le_bytes());
        }
        out.truncate(len);
        out
    }

    #[test]
    fn random_bytes_are_an_error_or_a_valid_model_never_a_panic() {
        for seed in [0xfeed_u64, 0xbeef, 0x5eed] {
            for len in [0usize, 1, 15, 16, 17, 31, 69, 200, 4096] {
                let bytes = random_bytes(seed, len);
                // The container is canonical: a model that parses re-serializes to the very
                // bytes it came from.
                if let Ok(model) = GbmModel::from_bytes(&bytes) {
                    assert_eq!(model.to_bytes(), bytes, "seed {seed} len {len}");
                }
                if let Ok(model) = MulticlassGbmModel::from_bytes(&bytes) {
                    assert_eq!(model.to_bytes(), bytes, "seed {seed} len {len}");
                }
            }
        }
    }

    /// Byte offsets of every one-byte tag in a `GbmModel` file: each node's tag (walking the
    /// depth-first body) and the trailing loss tag.
    fn gbm_tag_offsets(bytes: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut pos = 20; // header (16) + tree count (4)
        walk_node_tags(bytes, &mut pos, &mut out);
        out.push(bytes.len() - 1); // the loss tag, the file's last byte
        out
    }

    /// Collect a node's tag offset and recurse depth-first, mirroring `TreeNode::to_bytes`'s
    /// layout: leaf = tag + f64; split = tag + feature + bin + missing byte.
    fn walk_node_tags(bytes: &[u8], pos: &mut usize, out: &mut Vec<usize>) {
        out.push(*pos);
        match bytes[*pos] {
            0 => *pos += 9,
            1 => {
                *pos += 14;
                walk_node_tags(bytes, pos, out);
                walk_node_tags(bytes, pos, out);
            }
            other => panic!("test helper walked a non-node byte {other} at {}", *pos - 1),
        }
    }

    #[test]
    fn flipping_any_tag_byte_is_an_error() {
        let bytes = tiny_model().to_bytes();
        let offsets = gbm_tag_offsets(&bytes);
        assert_eq!(offsets.len(), 4); // root split, two leaf tags, loss tag
        for at in offsets {
            let mut flipped = bytes.clone();
            flipped[at] ^= 0xff;
            match GbmModel::from_bytes(&flipped) {
                Err(ModelFileError::InvalidTag { offset, .. }) => assert_eq!(offset, at),
                other => panic!("tag flip at {at}: expected InvalidTag, got {other:?}"),
            }
        }
    }

    #[test]
    fn flipping_any_node_tag_in_a_multiclass_file_is_an_error() {
        let bytes = tiny_multiclass().to_bytes();
        let mut offsets = Vec::new();
        let mut pos = 20; // header (16) + class count (4)
        for class_trees in &tiny_multiclass().trees {
            pos += 4; // the class's tree count
            for _ in 0..class_trees.len() {
                walk_node_tags(&bytes, &mut pos, &mut offsets);
            }
        }
        assert_eq!(offsets.len(), 3); // one leaf in class 0, two in class 1
        for at in offsets {
            let mut flipped = bytes.clone();
            flipped[at] ^= 0xff;
            assert!(
                matches!(
                    MulticlassGbmModel::from_bytes(&flipped),
                    Err(ModelFileError::InvalidTag { offset, .. }) if offset == at
                ),
                "tag flip at {at} did not give InvalidTag at {at}"
            );
        }
    }

    #[test]
    fn wrong_magic_gives_wrong_magic() {
        let bytes = tiny_model().to_bytes();
        let bad = patched(&bytes, 0, b"XXXX");
        assert_eq!(
            GbmModel::from_bytes(&bad).err(),
            Some(ModelFileError::WrongMagic { found: *b"XXXX" })
        );
    }

    #[test]
    fn version_two_gives_unsupported_version() {
        let bytes = tiny_model().to_bytes();
        let bad = patched(&bytes, 4, &2u32.to_le_bytes());
        assert_eq!(
            GbmModel::from_bytes(&bad).err(),
            Some(ModelFileError::UnsupportedVersion { found: 2 })
        );
    }

    #[test]
    fn length_field_mismatch_is_invalid_shape() {
        let bytes = tiny_model().to_bytes();
        let len = bytes.len() as u64;
        let short = patched(&bytes, 8, &le_u64(len - 1));
        assert!(matches!(
            GbmModel::from_bytes(&short),
            Err(ModelFileError::InvalidShape { offset: 8, .. })
        ));
        let long = patched(&bytes, 8, &le_u64(len + 5));
        assert!(matches!(
            GbmModel::from_bytes(&long),
            Err(ModelFileError::InvalidShape { offset: 8, .. })
        ));
    }

    #[test]
    fn appended_bytes_are_trailing_bytes() {
        let mut bytes = tiny_model().to_bytes();
        bytes.extend_from_slice(&[0xab; 3]);
        let len = bytes.len() as u64;
        let bytes = patched(&bytes, 8, &le_u64(len)); // keep the header consistent
        assert_eq!(
            GbmModel::from_bytes(&bytes).err(),
            Some(ModelFileError::TrailingBytes { count: 3 })
        );
    }

    #[test]
    fn a_short_body_gives_truncated_with_the_field_sizes() {
        let mut bytes = tiny_model().to_bytes();
        bytes.pop(); // the loss tag byte, the file's last field
        let len = bytes.len() as u64;
        let bytes = patched(&bytes, 8, &le_u64(len)); // keep the header consistent
        assert_eq!(
            GbmModel::from_bytes(&bytes).err(),
            Some(ModelFileError::Truncated { needed: 1, have: 0 })
        );
    }

    #[test]
    fn multiclass_files_reject_bad_headers_and_trailing_bytes() {
        let bytes = tiny_multiclass().to_bytes();
        let bad = patched(&bytes, 0, b"nope");
        assert!(matches!(
            MulticlassGbmModel::from_bytes(&bad),
            Err(ModelFileError::WrongMagic { .. })
        ));

        let mut long = bytes.clone();
        long.extend_from_slice(&[0x00; 2]);
        let long = patched(&long, 8, &le_u64(long.len() as u64));
        assert_eq!(
            MulticlassGbmModel::from_bytes(&long).err(),
            Some(ModelFileError::TrailingBytes { count: 2 })
        );
    }
}

#[cfg(test)]
mod inference_allocation_tests {
    use super::*;

    #[test]
    fn scalar_binning_is_bit_exact_at_edges_missing_and_infinity() {
        let edges = [-2.0, 0.0, 0.0, 0.5, 1.0, 1.5];
        let values = [
            f64::NEG_INFINITY,
            -3.0,
            -2.0,
            -0.0,
            0.0,
            0.1,
            0.5,
            1.0,
            1.5,
            f64::INFINITY,
            f64::NAN,
        ];
        let expected = [0, 0, 0, 1, 1, 3, 3, 4, 5, 6, MISSING_BIN];
        assert_eq!(apply_quantile_edges(&values, &edges), expected);
        for (&value, &expected) in values.iter().zip(&expected) {
            assert_eq!(quantile_edge_bin(value, &edges), expected);
        }
    }

    #[test]
    fn owned_softmax_matches_reference_bits() {
        for scores in [
            vec![],
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![-1000.0, 0.0, 1000.0],
            vec![1.0, -0.5, 0.2, 10.0],
            vec![-0.0, 0.0, -700.0],
        ] {
            assert_eq!(
                softmax(&scores)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                softmax_owned(scores)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
}
