//! The model plan — the layer boost did not have: one [`Plan`] of defaults in
//! [`crate::train_gbm`]'s own units, a seeded train/validation split, round-by-round training
//! that stops once more than `patience` consecutive rounds have passed without a strictly
//! better score, a small reproducible hyperparameter search over that split, and a
//! per-feature split-count importance read off a trained [`GbmModel`].
//!
//! kumo-engine's plan (`packages/kumo-core/src/kumo_core/model_plan.py:1122-1134`) suggests a
//! small set of experiments, searches every list field of the plan
//! (`packages/kumo-core/src/kumo_core/automl/optuna_searcher.py:22-42`), and prunes each
//! trial by held-out score (`packages/kumo-core/src/kumo_core/model_plan.py:1180-1185`); the
//! functions here are boost's first take on the same three moves. Every default in [`Plan::suggest`] is the argument one example of this repository
//! passes to [`crate::train_gbm`] — the example and its line are named; none was tuned or
//! measured in this change, and none is invented.
//!
//! Nothing here re-implements a leaf or split step: each round goes through
//! `crate::boost_round`, the exact recursion [`crate::train_gbm`] runs, so the leaf value stays
//! [`crate::LeafStat::value_l1`]'s closed form and every tree is [`crate::grow_tree`]'s own.

use crate::{GbmModel, Loss, TreeNode, boost_round};
use std::fmt;

/// One training plan, in the units [`crate::train_gbm`] takes: `n_bins` distinct bin ids per
/// feature, `lambda` the leaf L2 strength, `alpha` the leaf L1 strength
/// ([`crate::LeafStat::value_l1`]), `max_depth` the tree depth bound, `min_rows_leaf` the
/// per-child row floor, `n_rounds` the boosting rounds, `learning_rate` the shrinkage every
/// tree's contribution is scaled by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    /// Distinct bin ids per feature — `train_gbm`'s `n_bins`.
    pub n_bins: u32,
    /// Leaf L2 strength — `train_gbm`'s `lambda`.
    pub lambda: f64,
    /// Leaf L1 strength — `train_gbm`'s `alpha`.
    pub alpha: f64,
    /// Tree depth bound — `train_gbm`'s `max_depth`.
    pub max_depth: u32,
    /// Per-child minimum row count — `train_gbm`'s `min_rows_leaf` (that parameter is `usize`;
    /// this field is `u32` and widens loss-free at the call).
    pub min_rows_leaf: u32,
    /// Boosting rounds — `train_gbm`'s `n_rounds`.
    pub n_rounds: u32,
    /// Shrinkage of every tree's contribution — `train_gbm`'s `learning_rate`.
    pub learning_rate: f64,
}

impl Plan {
    /// The suggested plan for `loss`, kumo-engine's `suggest_model_plan` move in
    /// [`crate::train_gbm`]'s units. Every default below is the argument one example of this
    /// repository passes to `train_gbm`; none was tuned or measured in this change.
    ///
    /// - `Squared`: every field from `examples/clickbench.rs:66`
    ///   — `train_gbm(&cols, &y, 256, 1.0, 0.0, 6, 1, 100, 0.3, Loss::Squared)`, the example's
    ///   held-out ClickBench regression fit.
    /// - `Logistic`: every field from `examples/tabarena.rs:26` with `nb = 256` fixed at
    ///   `examples/tabarena.rs:18` —
    ///   `train_gbm(&trb, &ytr, nb, 1.0, 0.0, 6, 20, 300, 0.1, Loss::Logistic)`, the example's
    ///   OpenML arena suite fit.
    #[must_use]
    pub fn suggest(loss: Loss) -> Plan {
        match loss {
            // examples/clickbench.rs:66.
            Loss::Squared => Plan {
                n_bins: 256,
                lambda: 1.0,
                alpha: 0.0,
                max_depth: 6,
                min_rows_leaf: 1,
                n_rounds: 100,
                learning_rate: 0.3,
            },
            // examples/tabarena.rs:26 (nb = 256, line 18).
            Loss::Logistic => Plan {
                n_bins: 256,
                lambda: 1.0,
                alpha: 0.0,
                max_depth: 6,
                min_rows_leaf: 20,
                n_rounds: 300,
                learning_rate: 0.1,
            },
        }
    }
}

/// What a plan-level call rejected — returned as [`Result`]'s `Err`, never a panic and never a
/// silent fallthrough.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanError {
    /// `holdout` lies outside `0.0..1.0` (NaN included — it fails both range ends).
    InvalidHoldout(f64),
    /// The split would leave one side empty: `n` rows, `n_valid` of them validation. For `n < 2`
    /// every `holdout` leaves a side empty.
    EmptySplitSide {
        /// The row count that was to be split.
        n: usize,
        /// The validation-side size the rounding produced.
        n_valid: usize,
    },
    /// The row count exceeds `u32::MAX` — row indices are `u32`, `train_gbm`'s own convention.
    TooManyRows(usize),
    /// The training targets are empty — `Loss::base_score` would divide `0/0`.
    EmptyTrain,
    /// The validation set is empty — no score could ever be computed.
    EmptyValidation,
    /// A bins column's row count does not match its targets' row count — the shape
    /// `train_gbm`'s own `feature_bins[f][r]` indexing would panic on. `column` counts
    /// `feature_bins` columns for training data and validation-bins columns for held-out data.
    ShapeMismatch {
        /// The offending column index.
        column: usize,
        /// That column's row count.
        column_rows: usize,
        /// The targets' row count.
        target_rows: usize,
    },
    /// `n_rounds` is 0 — no round can run, so no best round exists to report.
    NoRounds,
    /// The search space's product is empty (some list is empty) — no trial, no best.
    EmptySearchSpace,
    /// A held-out score came out not finite — a NaN validation target, or a squared error
    /// whose sum overflows to infinity. No round can score strictly better than the initial
    /// `+∞` against such a score, so the run is rejected here instead of coming back as
    /// `best_round 0`, `best_score +∞` and a model with no tree.
    NonFiniteHoldoutScore {
        /// The 1-based round whose held-out score was not finite.
        round: u32,
        /// The score itself (`NaN`, or an infinity).
        score: f64,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::InvalidHoldout(h) => {
                write!(f, "holdout {h} outside 0.0..1.0")
            }
            PlanError::EmptySplitSide { n, n_valid } => {
                write!(
                    f,
                    "split of {n} rows leaves a side empty (n_valid = {n_valid})"
                )
            }
            PlanError::TooManyRows(n) => {
                write!(f, "{n} rows exceed u32::MAX — row indices are u32")
            }
            PlanError::EmptyTrain => write!(f, "training targets are empty"),
            PlanError::EmptyValidation => write!(f, "validation set is empty"),
            PlanError::ShapeMismatch {
                column,
                column_rows,
                target_rows,
            } => write!(
                f,
                "column {column} has {column_rows} rows, targets have {target_rows}"
            ),
            PlanError::NoRounds => write!(f, "n_rounds is 0 — no round to train"),
            PlanError::EmptySearchSpace => {
                write!(f, "search space product is empty (a list is empty)")
            }
            PlanError::NonFiniteHoldoutScore { round, score } => {
                write!(f, "held-out score at round {round} is not finite: {score}")
            }
        }
    }
}

impl std::error::Error for PlanError {}

/// splitmix64 — the seeded `u64` stream every shuffle in this module runs on (the same generator
/// `examples/gpu_infer_dump.rs` seeds its synthetic fixtures with; no external RNG crate, so a
/// seed reproduces the same order on every platform). One step: add the golden ratio to the
/// state, then three xor/shift-multiply mixes.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fisher–Yates shuffle in place, driven by one splitmix64 stream seeded with `seed` — the seeded
/// reproducible ordering every list this module shuffles shares. `O(len)` time, in place.
fn shuffle<T>(v: &mut [T], seed: u64) {
    let mut state = seed;
    for i in (1..v.len()).rev() {
        let j = (splitmix64(&mut state) % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

/// Seeded, deterministic split of the row indices `0..n` into `(train, validation)` — each index
/// in exactly one list, the validation side holding `round(n·holdout)` rows (round-half-away-
/// from-zero). The permutation is a Fisher–Yates shuffle over `0..n` driven by one splitmix64
/// stream seeded with `seed` ([`shuffle`]'s generator); each side is then sorted ascending, so
/// the output is a pure function of `(n, holdout, seed)`. Cost: `O(n)` shuffle + `O(n log n)`
/// sorts, `O(n)` space.
///
/// Errors on a `holdout` outside `0.0..1.0`, on either side coming out empty (for `n < 2` every
/// `holdout` does), or on `n > u32::MAX` (row indices are `u32`, `train_gbm`'s own convention).
pub fn validation_split(
    n: usize,
    holdout: f64,
    seed: u64,
) -> Result<(Vec<u32>, Vec<u32>), PlanError> {
    if !(0.0..1.0).contains(&holdout) {
        return Err(PlanError::InvalidHoldout(holdout));
    }
    let n_u32 = u32::try_from(n).map_err(|_| PlanError::TooManyRows(n))?;
    // `n ≤ u32::MAX`, so `n as f64` is exact and `n_valid ≤ n` (holdout < 1.0).
    let n_valid = (n as f64 * holdout).round() as usize;
    if n_valid == 0 || n_valid == n {
        return Err(PlanError::EmptySplitSide { n, n_valid });
    }
    let mut perm: Vec<u32> = (0..n_u32).collect();
    shuffle(&mut perm, seed);
    let (valid_part, train_part) = perm.split_at(n_valid);
    let mut valid = valid_part.to_vec();
    valid.sort_unstable();
    let mut train = train_part.to_vec();
    train.sort_unstable();
    Ok((train, valid))
}

/// One early-stopped run's outcome. The model is truncated to the best round: `model.trees` holds
/// exactly `best_round` trees.
#[derive(Debug)]
pub struct EarlyStop {
    /// The ensemble at the best round — `learning_rate`-scaled trees plus the base score,
    /// prediction-ready like any [`GbmModel`].
    pub model: GbmModel,
    /// The 1-based round whose held-out score was best. Always `≥ 1`: a run whose held-out
    /// score is ever not finite is rejected ([`PlanError::NonFiniteHoldoutScore`]), and round
    /// 1's finite score always beats the initial `+∞`, so some round is always best.
    pub best_round: u32,
    /// That round's held-out score — mean log-loss under [`Loss::Logistic`], RMSE under
    /// [`Loss::Squared`] (the same numbers [`train_with_early_stopping`]'s doc lists).
    pub best_score: f64,
    /// Rounds actually trained (≤ `plan.n_rounds`; equal when early stopping never fired).
    pub rounds_run: u32,
}

/// Every column must hold exactly one bin id per target row — the shape `train_gbm`'s own
/// `feature_bins[f][r]` indexing assumes; a mismatch would panic deep inside the crate, so the
/// plan layer rejects it here.
fn check_shape(columns: &[Vec<u32>], y: &[f64]) -> Result<(), PlanError> {
    for (column, col) in columns.iter().enumerate() {
        if col.len() != y.len() {
            return Err(PlanError::ShapeMismatch {
                column,
                column_rows: col.len(),
                target_rows: y.len(),
            });
        }
    }
    Ok(())
}

/// Mean held-out log-loss: `−mean(y·ln p + (1−y)·ln(1−p))` over the rows, `p` the model's
/// calibrated probability clamped to `[1e-6, 1−1e-6]` — the same floor `Loss::base_score` uses,
/// keeping `ln p` finite where the sigmoid saturates to exactly `0`/`1`. `O(n·f)` to gather each
/// row's bins plus the tree walks themselves.
fn log_loss(model: &GbmModel, bins: &[Vec<u32>], y: &[f64]) -> f64 {
    let total: f64 = (0..y.len())
        .map(|r| {
            let row: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            let p = model.predict_proba_row(&row).clamp(1e-6, 1.0 - 1e-6);
            -(y[r] * p.ln() + (1.0 - y[r]) * (1.0 - p).ln())
        })
        .sum();
    total / y.len() as f64
}

/// Held-out RMSE: `sqrt(mean((pred − y)²))` of the raw score — under [`Loss::Squared`] the raw
/// score IS the prediction. `O(n·f)` as [`log_loss`].
fn rmse(model: &GbmModel, bins: &[Vec<u32>], y: &[f64]) -> f64 {
    let total: f64 = (0..y.len())
        .map(|r| {
            let row: Vec<u32> = bins.iter().map(|col| col[r]).collect();
            let d = model.predict_row(&row) - y[r];
            d * d
        })
        .sum();
    (total / y.len() as f64).sqrt()
}

/// Train `plan.n_rounds` rounds one at a time through [`crate::train_gbm`]'s own path — each
/// round calls `crate::boost_round` (the recursion `train_gbm` itself runs) with `rounds_left =
/// 1`, so the leaf step stays [`crate::grow_tree`]'s closed form, never re-implemented here; the
/// round's prediction update (`preds[i] += learning_rate · tree.predict(row)`) is the same one
/// `boost_round` applies, recomputed here because that function keeps its `preds` internal and
/// returns only trees. After each round the held-out set is scored: mean log-loss under
/// [`Loss::Logistic`] (probabilities clamped as [`log_loss`] documents), RMSE under
/// [`Loss::Squared`]. The run stops once more than `patience` consecutive rounds have passed
/// without a strictly better score — so `patience = 0` stops at the first round that fails to
/// improve, and `patience ≥ n_rounds` never stops early — and the returned model is truncated to
/// [`EarlyStop::best_round`].
///
/// Errors: empty train targets, an empty validation set, a bins column whose row count does not
/// match its targets (training or validation — [`PlanError::ShapeMismatch`]), more rows than
/// `u32::MAX`, `plan.n_rounds == 0`, or a held-out score that is not finite
/// ([`PlanError::NonFiniteHoldoutScore`] — a NaN validation target, or a squared error that
/// overflows; no round can be best against such a score, so the run is rejected rather than
/// returned as round 0).
///
/// Cost: per round one `grow_tree` over the train rows (the crate's own cost) plus one held-out
/// forward pass over all trees so far — `O(n_valid · n_features)` bin gathers and
/// `O(n_valid · trees)` walks — so held-out scoring alone is `O(n_rounds²)` across the call.
pub fn train_with_early_stopping(
    feature_bins: &[Vec<u32>],
    y: &[f64],
    plan: &Plan,
    loss: Loss,
    valid: (&[Vec<u32>], &[f64]),
    patience: u32,
) -> Result<EarlyStop, PlanError> {
    if y.is_empty() {
        return Err(PlanError::EmptyTrain);
    }
    check_shape(feature_bins, y)?;
    let (valid_bins, valid_y) = valid;
    if valid_y.is_empty() {
        return Err(PlanError::EmptyValidation);
    }
    check_shape(valid_bins, valid_y)?;
    if plan.n_rounds == 0 {
        return Err(PlanError::NoRounds);
    }
    let n_rows = y.len();
    let n_rows_u32 = u32::try_from(n_rows).map_err(|_| PlanError::TooManyRows(n_rows))?;
    let base_score = loss.base_score(y);
    let mut preds = vec![base_score; n_rows];
    let all_rows: Vec<u32> = (0..n_rows_u32).collect();
    let mut trees: Vec<TreeNode> = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut best_round = 0u32;
    let mut rounds_without_improvement = 0u32;
    let mut rounds_run = 0u32;
    for round in 1..=plan.n_rounds {
        // `boost_round` takes `preds` by value (it threads them through its recursion), so each
        // round hands it a copy and applies the same update in place here.
        trees = boost_round(
            feature_bins,
            y,
            preds.clone(),
            trees,
            1,
            plan.n_bins,
            plan.lambda,
            plan.alpha,
            plan.max_depth,
            plan.min_rows_leaf as usize,
            plan.learning_rate,
            &all_rows,
            loss,
        );
        let latest = trees
            .last()
            .expect("boost_round with rounds_left 1 appends one tree");
        for (r, p) in preds.iter_mut().enumerate() {
            let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
            *p += plan.learning_rate * latest.predict(&row_bins);
        }
        rounds_run = round;
        let partial = GbmModel {
            trees: trees.clone(),
            learning_rate: plan.learning_rate,
            base_score,
            loss,
        };
        let score = match loss {
            Loss::Logistic => log_loss(&partial, valid_bins, valid_y),
            Loss::Squared => rmse(&partial, valid_bins, valid_y),
        };
        if !score.is_finite() {
            return Err(PlanError::NonFiniteHoldoutScore { round, score });
        }
        if score < best_score {
            best_score = score;
            best_round = round;
            rounds_without_improvement = 0;
        } else {
            // Not strictly better than the best so far: one more consecutive round without
            // improvement; more than `patience` of those in a row stops the run.
            rounds_without_improvement += 1;
            if rounds_without_improvement > patience {
                break;
            }
        }
    }
    trees.truncate(best_round as usize);
    Ok(EarlyStop {
        model: GbmModel {
            trees,
            learning_rate: plan.learning_rate,
            base_score,
            loss,
        },
        best_round,
        best_score,
        rounds_run,
    })
}

/// The searched slice of the plan: these four fields vary over their lists; every other field
/// (`n_bins`, `alpha`, `min_rows_leaf`) stays fixed at the base [`Plan`]'s value.
#[derive(Clone, Debug)]
pub struct SearchSpace {
    /// Candidate tree depth bounds.
    pub max_depth: Vec<u32>,
    /// Candidate shrinkages.
    pub learning_rate: Vec<f64>,
    /// Candidate leaf L2 strengths.
    pub lambda: Vec<f64>,
    /// Candidate round counts.
    pub n_rounds: Vec<u32>,
}

/// Every trial's `(plan, score)`, sorted best-first (`trials[0]` == `best`), the score each
/// trial's own early stop reported ([`EarlyStop::best_score`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SearchReport {
    /// The best trial's plan and score.
    pub best: (Plan, f64),
    /// All trials, best first (ties keep visit order, `f64::total_cmp`).
    pub trials: Vec<(Plan, f64)>,
}

/// Search the cartesian product of `space`'s four list fields — kumo-engine's "every list field
/// of the plan is searched" move — the other [`Plan`] fields fixed at `plan`'s. The product is
/// visited in a seeded reproducible order ([`shuffle`], one splitmix64 stream seeded with
/// `seed`); each trial trains with [`train_with_early_stopping`] at patience 1 (the pruning
/// patience kumo-engine's own plan trainer uses, `model_plan.py:1180-1185`) and reports its
/// early-stop best score; the report is sorted best-first ([`SearchReport`]). **The caller
/// bounds the cost through the list sizes**: the trial count is the product of the four list
/// lengths, and each trial trains up to its own `n_rounds` (early stopping may cut that short).
///
/// Errors: [`train_with_early_stopping`]'s, checked once per trial and propagated — a trial
/// whose held-out score is not finite fails the whole search
/// ([`PlanError::NonFiniteHoldoutScore`]) — plus an empty product — any [`SearchSpace`] list
/// empty ([`PlanError::EmptySearchSpace`]).
pub fn search(
    feature_bins: &[Vec<u32>],
    y: &[f64],
    plan: &Plan,
    space: &SearchSpace,
    loss: Loss,
    valid: (&[Vec<u32>], &[f64]),
    seed: u64,
) -> Result<SearchReport, PlanError> {
    let mut product: Vec<Plan> = Vec::with_capacity(
        space.max_depth.len()
            * space.learning_rate.len()
            * space.lambda.len()
            * space.n_rounds.len(),
    );
    for &max_depth in &space.max_depth {
        for &learning_rate in &space.learning_rate {
            for &lambda in &space.lambda {
                for &n_rounds in &space.n_rounds {
                    product.push(Plan {
                        n_bins: plan.n_bins,
                        lambda,
                        alpha: plan.alpha,
                        max_depth,
                        min_rows_leaf: plan.min_rows_leaf,
                        n_rounds,
                        learning_rate,
                    });
                }
            }
        }
    }
    if product.is_empty() {
        return Err(PlanError::EmptySearchSpace);
    }
    shuffle(&mut product, seed);
    let mut trials: Vec<(Plan, f64)> = Vec::with_capacity(product.len());
    for trial_plan in &product {
        let stop = train_with_early_stopping(feature_bins, y, trial_plan, loss, valid, 1)?;
        trials.push((*trial_plan, stop.best_score));
    }
    trials.sort_by(|a, b| a.1.total_cmp(&b.1));
    let best = trials[0];
    Ok(SearchReport { best, trials })
}

/// Per-feature split-count importance read off a trained model's stored splits. **What this
/// computes, exactly:** `grow_tree` computes each split's gain while growing
/// ([`crate::best_split_with_missing`], [`crate::LeafStat::gain_l1`]) but does not store it — a
/// `TreeNode::Split` carries only `feature`/`bin`/`missing_goes_left`/children (in `grow_tree_h`
/// the winner's gain is bound to `_gain` and dropped), and no per-node `(Σgrad, Σhess)` ledger
/// survives in the model, so the training-time gain of a stored split is not recoverable from
/// the model alone. What the stored tree does carry per split is which feature it cut. This
/// returns, per feature, the number of splits grown on it — `1.0` per `TreeNode::Split` whose
/// feature is `f`, summed over every tree — the "weight" split-count importance XGBoost documents alongside
/// gain. Length: one entry per feature that appears in any split (`max split feature + 1`); a
/// model with no splits returns an empty vector. Cost: `O(total split nodes)`, one recursive
/// walk per tree.
#[must_use]
pub fn split_count_importance(model: &GbmModel) -> Vec<f64> {
    fn accumulate(node: &TreeNode, counts: &mut Vec<f64>) {
        match node {
            TreeNode::Leaf { .. } => {}
            TreeNode::Split {
                feature,
                left,
                right,
                ..
            } => {
                if *feature >= counts.len() {
                    counts.resize(*feature + 1, 0.0);
                }
                counts[*feature] += 1.0;
                accumulate(left, counts);
                accumulate(right, counts);
            }
        }
    }
    let mut counts = Vec::new();
    for tree in &model.trees {
        accumulate(tree, &mut counts);
    }
    counts
}

/// [`split_count_importance`] divided by its sum — each feature's fraction of the total split mass. A
/// zero sum (only possible with no splits at all, since every split contributes `1.0`) returns
/// the same-shaped zero vector instead of dividing: never a `NaN` share.
#[must_use]
pub fn split_count_importance_share(model: &GbmModel) -> Vec<f64> {
    let importance = split_count_importance(model);
    let total: f64 = importance.iter().sum();
    if total == 0.0 {
        return vec![0.0; importance.len()];
    }
    importance.iter().map(|&v| v / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight rows, one feature, two bins — the separable fixture `lib.rs`'s own
    /// `logistic_boosting_separates_and_calibrates` uses.
    fn separable() -> (Vec<Vec<u32>>, Vec<f64>) {
        (
            vec![vec![0, 0, 0, 0, 1, 1, 1, 1]],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        )
    }

    /// The separable plan fixture: small and fast, `n_rounds` high enough that early stopping
    /// has room to fire.
    fn small_plan(n_rounds: u32) -> Plan {
        Plan {
            n_bins: 2,
            lambda: 1.0,
            alpha: 0.0,
            max_depth: 3,
            min_rows_leaf: 1,
            n_rounds,
            learning_rate: 0.3,
        }
    }

    #[test]
    fn early_stopping_stops_and_returns_the_best_round() {
        // Train on the separable set, validate against the LABEL-FLIPPED set: every training
        // round moves predictions away from the flipped validation labels, so the held-out
        // score worsens monotonically and early stopping must fire immediately after round 1.
        let (train_bins, y) = separable();
        let valid_bins = train_bins.clone();
        let flipped_y: Vec<f64> = y.iter().map(|&v| 1.0 - v).collect();
        let stop = train_with_early_stopping(
            &train_bins,
            &y,
            &small_plan(30),
            Loss::Logistic,
            (&valid_bins, &flipped_y),
            2,
        )
        .expect("shapes match");
        // patience 2: round 1 sets the best, rounds 2-4 fail to improve (3 > 2) -> stop at 4.
        assert_eq!(stop.rounds_run, 4, "should stop four rounds in, not run 30");
        assert_eq!(stop.best_round, 1, "round 1 was the only improving round");
        assert_eq!(
            stop.model.trees.len(),
            1,
            "model truncated to the best round"
        );
        // best_score is the score of the model actually returned.
        let rescored = log_loss(&stop.model, &valid_bins, &flipped_y);
        assert!((rescored - stop.best_score).abs() < 1e-12);
        assert!(stop.best_score.is_finite() && stop.best_score > 0.0);
        // The returned (best-round) model is a real stump: it separates its own training rows.
        for r in 0..y.len() {
            let row: Vec<u32> = train_bins.iter().map(|col| col[r]).collect();
            let p = stop.model.predict_proba_row(&row);
            assert_eq!(f64::from(p >= 0.5), y[r], "row {r}: p={p}");
        }
    }

    #[test]
    fn patience_zero_stops_at_the_first_round_without_improvement() {
        let (train_bins, y) = separable();
        let valid_bins = train_bins.clone();
        let flipped_y: Vec<f64> = y.iter().map(|&v| 1.0 - v).collect();
        let stop = train_with_early_stopping(
            &train_bins,
            &y,
            &small_plan(30),
            Loss::Logistic,
            (&valid_bins, &flipped_y),
            0,
        )
        .expect("shapes match");
        // Round 1 improves over +inf; round 2 does not -> stop immediately.
        assert_eq!(stop.rounds_run, 2);
        assert_eq!(stop.best_round, 1);
        assert_eq!(stop.model.trees.len(), 1);
    }

    #[test]
    fn a_nan_validation_target_is_rejected_with_no_model() {
        // One NaN validation target poisons the held-out RMSE: no round can ever score
        // strictly better than the initial +inf, so the run must be rejected instead of
        // coming back as best_round 0, best_score +inf and a model with no tree.
        let (train_bins, y) = separable();
        let valid_bins = train_bins.clone();
        let mut valid_y = y.clone();
        valid_y[3] = f64::NAN;
        let err = train_with_early_stopping(
            &train_bins,
            &y,
            &small_plan(5),
            Loss::Squared,
            (&valid_bins, &valid_y),
            1,
        )
        .expect_err("a NaN validation target must be an error, not a treeless model");
        match err {
            PlanError::NonFiniteHoldoutScore { round, score } => {
                assert_eq!(round, 1);
                assert!(
                    score.is_nan(),
                    "the score must be the NaN the loss produced"
                );
            }
            other => panic!("expected NonFiniteHoldoutScore, got {other:?}"),
        }
    }

    #[test]
    fn no_early_stop_matches_train_gbm_round_for_round() {
        // With patience beyond n_rounds every round runs; the returned model must sit on
        // train_gbm's own path: its per-row predictions equal train_gbm's ensemble truncated to
        // the same best round.
        let (train_bins, y) = separable();
        let plan = small_plan(12);
        let stop = train_with_early_stopping(
            &train_bins,
            &y,
            &plan,
            Loss::Logistic,
            (&train_bins, &y),
            1_000,
        )
        .expect("shapes match");
        assert_eq!(stop.rounds_run, 12, "patience 1000 never stops early");
        let full = crate::train_gbm(
            &train_bins,
            &y,
            plan.n_bins,
            plan.lambda,
            plan.alpha,
            plan.max_depth,
            plan.min_rows_leaf as usize,
            plan.n_rounds,
            plan.learning_rate,
            Loss::Logistic,
        );
        let mut truncated = full.trees.clone();
        truncated.truncate(stop.best_round as usize);
        for r in 0..y.len() {
            let row: Vec<u32> = train_bins.iter().map(|col| col[r]).collect();
            let expected = full.base_score
                + full.learning_rate * truncated.iter().map(|t| t.predict(&row)).sum::<f64>();
            assert!(
                (stop.model.predict_row(&row) - expected).abs() < 1e-12,
                "row {r} diverged from train_gbm's path"
            );
        }
    }

    #[test]
    fn empty_validation_and_bad_shapes_are_errors() {
        let (train_bins, y) = separable();
        let plan = small_plan(5);
        // Empty validation.
        let err = train_with_early_stopping(
            &train_bins,
            &y,
            &plan,
            Loss::Logistic,
            (&Vec::new(), &Vec::new()),
            1,
        )
        .expect_err("empty validation must be an error");
        assert_eq!(err, PlanError::EmptyValidation);
        // Validation bins longer than validation targets.
        let err = train_with_early_stopping(
            &train_bins,
            &y,
            &plan,
            Loss::Logistic,
            (&[vec![0; 9]], &[0.0; 8]),
            1,
        )
        .expect_err("shape mismatch must be an error");
        assert_eq!(
            err,
            PlanError::ShapeMismatch {
                column: 0,
                column_rows: 9,
                target_rows: 8
            }
        );
        // Training bins shorter than the targets.
        let err = train_with_early_stopping(
            &[vec![0; 7]],
            &y,
            &plan,
            Loss::Logistic,
            (&train_bins, &y),
            1,
        )
        .expect_err("shape mismatch must be an error");
        assert_eq!(
            err,
            PlanError::ShapeMismatch {
                column: 0,
                column_rows: 7,
                target_rows: 8
            }
        );
        // n_rounds 0 and empty train.
        let err = train_with_early_stopping(
            &train_bins,
            &y,
            &small_plan(0),
            Loss::Logistic,
            (&train_bins, &y),
            1,
        )
        .expect_err("n_rounds 0 must be an error");
        assert_eq!(err, PlanError::NoRounds);
        let err = train_with_early_stopping(
            &Vec::new(),
            &Vec::new(),
            &plan,
            Loss::Logistic,
            (&train_bins, &y),
            1,
        )
        .expect_err("empty train must be an error");
        assert_eq!(err, PlanError::EmptyTrain);
    }

    #[test]
    fn validation_split_is_deterministic_and_covers_each_row_once() {
        let (train_a, valid_a) = validation_split(100, 0.25, 7).expect("valid inputs");
        let (train_b, valid_b) = validation_split(100, 0.25, 7).expect("valid inputs");
        assert_eq!(train_a, train_b, "same seed, same train side");
        assert_eq!(valid_a, valid_b, "same seed, same validation side");
        assert_eq!(valid_a.len(), 25, "round(100 * 0.25) validation rows");
        assert_eq!(train_a.len(), 75);
        let mut all = train_a.clone();
        all.extend(&valid_a);
        all.sort_unstable();
        let expected: Vec<u32> = (0..100).collect();
        assert_eq!(all, expected, "each index in exactly one side");
        // n = 5, holdout 0.4 -> 2 validation rows, 3 train rows.
        let (train, valid) = validation_split(5, 0.4, 42).expect("valid inputs");
        assert_eq!((train.len(), valid.len()), (3, 2));
        let mut all = train.clone();
        all.extend(&valid);
        all.sort_unstable();
        assert_eq!(all, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn validation_split_rejects_degenerate_inputs() {
        assert_eq!(
            validation_split(10, 1.5, 0),
            Err(PlanError::InvalidHoldout(1.5))
        );
        assert_eq!(
            validation_split(10, -0.1, 0),
            Err(PlanError::InvalidHoldout(-0.1))
        );
        // n = 0: both sides empty.
        assert!(matches!(
            validation_split(0, 0.5, 0),
            Err(PlanError::EmptySplitSide { n: 0, n_valid: 0 })
        ));
        // n = 1: holdout 0.5 rounds to 1 validation row -> train empty.
        assert!(matches!(
            validation_split(1, 0.5, 0),
            Err(PlanError::EmptySplitSide { n: 1, n_valid: 1 })
        ));
        // n = 1: holdout 0.1 rounds to 0 -> validation empty.
        assert!(matches!(
            validation_split(1, 0.1, 0),
            Err(PlanError::EmptySplitSide { n: 1, n_valid: 0 })
        ));
        // n = 5: holdout 0.0 -> validation empty; holdout 1.0 is out of range.
        assert!(matches!(
            validation_split(5, 0.0, 0),
            Err(PlanError::EmptySplitSide { n: 5, n_valid: 0 })
        ));
        assert_eq!(
            validation_split(5, 1.0, 0),
            Err(PlanError::InvalidHoldout(1.0))
        );
    }

    #[test]
    fn search_is_reproducible_and_visits_exactly_the_product() {
        let (train_bins, y) = separable();
        let valid_bins = train_bins.clone();
        let flipped_y: Vec<f64> = y.iter().map(|&v| 1.0 - v).collect();
        let base = small_plan(10);
        let space = SearchSpace {
            max_depth: vec![1, 3],
            learning_rate: vec![0.05, 0.1, 0.3],
            lambda: vec![1.0],
            n_rounds: vec![5, 10],
        };
        let first = search(
            &train_bins,
            &y,
            &base,
            &space,
            Loss::Logistic,
            (&valid_bins, &flipped_y),
            11,
        )
        .expect("valid inputs");
        let second = search(
            &train_bins,
            &y,
            &base,
            &space,
            Loss::Logistic,
            (&valid_bins, &flipped_y),
            11,
        )
        .expect("valid inputs");
        assert_eq!(first, second, "same seed, identical report");
        // 2 depths x 3 learning rates x 1 lambda x 2 round counts = 12 trials.
        assert_eq!(first.trials.len(), 12);
        assert_eq!(first.best, first.trials[0], "best first");
        for pair in first.trials.windows(2) {
            assert!(
                pair[0].1 <= pair[1].1,
                "trials sorted best-first: {} > {}",
                pair[0].1,
                pair[1].1
            );
        }
        // The visited set is exactly the product, each combination once.
        let mut visited: Vec<(u32, f64, u32)> = first
            .trials
            .iter()
            .map(|(p, _)| (p.max_depth, p.learning_rate, p.n_rounds))
            .collect();
        visited.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in the trial keys"));
        let mut expected: Vec<(u32, f64, u32)> = Vec::new();
        for &d in &space.max_depth {
            for &lr in &space.learning_rate {
                for &rounds in &space.n_rounds {
                    expected.push((d, lr, rounds));
                }
            }
        }
        expected.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in the trial keys"));
        assert_eq!(visited, expected);
        // Every trial kept the base plan's fixed fields.
        for (p, _) in &first.trials {
            assert_eq!(
                (p.n_bins, p.alpha, p.min_rows_leaf),
                (base.n_bins, base.alpha, base.min_rows_leaf)
            );
        }
    }

    #[test]
    fn empty_search_space_is_an_error() {
        let (train_bins, y) = separable();
        let base = small_plan(5);
        let space = SearchSpace {
            max_depth: vec![3],
            learning_rate: Vec::new(),
            lambda: vec![1.0],
            n_rounds: vec![10],
        };
        assert_eq!(
            search(
                &train_bins,
                &y,
                &base,
                &space,
                Loss::Logistic,
                (&train_bins, &y),
                0
            ),
            Err(PlanError::EmptySearchSpace)
        );
    }

    #[test]
    fn split_count_importance_of_a_one_split_tree_is_one_on_that_feature() {
        // Feature 0 is constant (one bin everywhere), feature 1 separable: the root must split
        // on feature 1 and nowhere else, so the one-split model's split-count importance is [0, 1].
        let feature_bins = vec![vec![0, 0, 0, 0, 0, 0, 0, 0], vec![0, 0, 0, 0, 1, 1, 1, 1]];
        let (_, y) = separable();
        let model = crate::train_gbm(&feature_bins, &y, 2, 1.0, 0.0, 1, 1, 1, 0.3, Loss::Logistic);
        let importance = split_count_importance(&model);
        assert_eq!(importance, vec![0.0, 1.0]);
        let share = split_count_importance_share(&model);
        assert_eq!(share, vec![0.0, 1.0], "the splitting feature's share is 1");
    }

    #[test]
    fn no_split_model_gives_an_empty_split_count_importance_and_no_nan_share() {
        // A constant target: every round's root gain is 0, so every tree is a single leaf.
        let (train_bins, _) = separable();
        let y = vec![0.0; 8];
        let model = crate::train_gbm(&train_bins, &y, 2, 1.0, 0.0, 4, 1, 3, 0.1, Loss::Squared);
        let importance = split_count_importance(&model);
        assert!(
            importance.is_empty(),
            "no split -> no feature entry, got {importance:?}"
        );
        let share = split_count_importance_share(&model);
        assert!(share.is_empty());
        assert!(share.iter().all(|v| !v.is_nan()), "no divide-by-zero NaN");
    }
}
