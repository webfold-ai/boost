//! From a parsed query to labelled training rows: the anchor plan, the split stages, and the
//! table builder that turns one [`PredictiveQuery`] into `(features, label)` rows at many past
//! anchor times.
//!
//! Everything here is point-in-time correct by construction. Rows are attached to an entity
//! through the schema's edges and are visible to an anchor only when their time is at or before
//! it: windows are half-open on the left and closed on the right (`lo < t <= hi`), so an entry
//! exactly at the anchor is input for the features and the filter, and never part of the label
//! — the same cut kumo-engine draws (`packages/kumo-core/src/kumo_core/training/splits.py`).
//!
//! Two shapes meet here:
//!
//! * [`TableData`] — one table's rows in dense-id layout: epoch-second times (if the table is
//!   temporal), dense `u32` keys, numeric `f64` columns, and per-edge foreign keys. Categorical
//!   columns exist in the [`Schema`](crate::pquery::query::Schema) but carry no data and are
//!   **not features** in this slice.
//! * [`TrainingTable`] — the output: column-major features, the label vector `y`, per-row
//!   [`SplitStage`], entity key and anchor time.
//!
//! The label of a row is the target aggregation over the query's forward window at the anchor
//! (compared against the constant for a [`Target::Binary`](crate::pquery::query::Target)
//! query); the features are the entity's own numeric columns (taken as-is, static in this
//! slice) and, for every edge pointing at the entity table, backward-window count/sum/avg/min/max
//! aggregates over each numeric child column under the fixed windows of this slice: all
//! history, 90 days, 30 days and 7 days. [`FeatureSet`] gates this first pair of families
//! and four more — per-edge row counts, the entity's age at the anchor, per-edge recency,
//! and two-hop path aggregates through the child rows — behind
//! [`training_table_with`]; the plain [`training_table`] runs the default, the two
//! original families.
//!
//! Windows are computed through the link store: one `apeiron::map::hashtrinity::Links` per
//! edge into the entity table, each window's rows cut out by `Links::window` at the anchor
//! (`lo < t <= hi` over time-ascending rows). The plain scan of the entity's child rows
//! (`aggregate_naive`) stays, compiled for the tests only, as the oracle the parity test
//! checks the link-store path against.

use std::collections::HashMap;

use apeiron::map::hashtrinity::{Links, build as links_build};

use crate::pquery::query::{
    ALL_HISTORY, Agg, ColumnKind, Condition, PredictiveQuery, QueryError, Schema, Target, Window,
    split_fqn,
};

/// One table's rows in the dense-id layout this crate trains on. Keys and foreign keys are
/// dense `u32` ids the caller assigned; times are seconds since the epoch; the numeric columns
/// are `f64`. Categorical columns are not features in this slice: their data is not carried
/// here at all — `columns` holds only the numeric columns, parallel to the table def's
/// `Numeric` entries.
#[derive(Clone, Debug, Default)]
pub struct TableData {
    /// Seconds since the epoch, one per row; `None` for a table without a time column. A
    /// temporal query refuses to run over a table whose times are absent.
    pub times: Option<Vec<i64>>,
    /// The dense primary-key id of each row.
    pub keys: Vec<u32>,
    /// Column-major numeric values, parallel to the table def's `Numeric` columns (see
    /// [`Schema::numeric_data_pos`](crate::pquery::query::Schema::numeric_data_pos)).
    pub columns: Vec<Vec<f64>>,
    /// Foreign keys keyed by the index of the edge in
    /// [`Schema::edges`](crate::pquery::query::Schema::edges) whose `src_table` is this table:
    /// one parent key per row.
    pub fkeys: HashMap<usize, Vec<u32>>,
}

/// All tables' data, parallel to [`Schema::tables`](crate::pquery::query::Schema::tables).
#[derive(Clone, Debug, Default)]
pub struct Tables {
    /// One [`TableData`] per schema table, by table index.
    pub tables: Vec<TableData>,
}

/// Where an anchor sits in the train/validation/test order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitStage {
    /// The earliest anchors: the model trains on these rows.
    Train,
    /// The anchors after the training span: model selection reads these.
    Valid,
    /// The last anchors: held out for the final measurement.
    Test,
}

/// The anchor plan: anchors run from `first` to `last_time - horizon` at `spacing` (all in
/// seconds since the epoch), and the anchors are split into [`SplitStage`]s by time in the
/// order train, validation, test — the temporal split kumo defaults to (`0.8/0.1/0.1`, the
/// test span being the remainder `1 - train - valid`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorPlan {
    /// How far ahead of an anchor the label window may reach, in seconds. No anchor sits
    /// within `horizon` of the last event, so no label reads unwritten future.
    pub horizon: i64,
    /// The spacing between anchors, in seconds; positive.
    pub spacing: i64,
    /// The first anchor, in seconds since the epoch.
    pub first: i64,
    /// The fraction of the anchor span given to [`SplitStage::Train`].
    pub train_fraction: f64,
    /// The fraction given to [`SplitStage::Valid`]; the rest is [`SplitStage::Test`].
    pub valid_fraction: f64,
}

impl AnchorPlan {
    /// The stage of each anchor time: train up to `first + train_fraction · span`, validation
    /// up to `first + (train + valid) · span`, test for the rest. An empty anchor list needs no
    /// stages; the fractions are validated either way.
    ///
    /// # Errors
    ///
    /// [`QueryError::BadAnchorPlan`] when a fraction is outside `[0, 1]` or the two sum above 1
    /// (the fractions need not sum to exactly 1: the remainder is the test span).
    pub fn stages(&self, anchor_times: &[i64]) -> Result<Vec<SplitStage>, QueryError> {
        check_fractions(self.train_fraction, self.valid_fraction)?;
        let Some(&first) = anchor_times.first() else {
            return Ok(Vec::new());
        };
        let last = anchor_times[anchor_times.len() - 1];
        let span = (last - first) as f64; // ascending times, so the difference fits i64
        let train_end = first as f64 + self.train_fraction * span;
        let valid_end = first as f64 + (self.train_fraction + self.valid_fraction) * span;
        Ok(anchor_times
            .iter()
            .map(|&a| {
                let af = a as f64;
                if af <= train_end {
                    SplitStage::Train
                } else if af <= valid_end {
                    SplitStage::Valid
                } else {
                    SplitStage::Test
                }
            })
            .collect())
    }
}

/// The fractions must be finite and in `[0, 1]`, and may sum to at most 1 (the remainder is the
/// test span; a sum above 1 would order test before validation).
fn check_fractions(train: f64, valid: f64) -> Result<(), QueryError> {
    for (name, f) in [("train", train), ("valid", valid)] {
        if !(0.0..=1.0).contains(&f) {
            return Err(QueryError::BadAnchorPlan {
                reason: format!("the {name} fraction {f} is outside [0, 1]"),
            });
        }
    }
    if train + valid > 1.0 {
        return Err(QueryError::BadAnchorPlan {
            reason: format!(
                "the train and valid fractions sum to {}, above 1",
                train + valid
            ),
        });
    }
    Ok(())
}

/// The anchor times: `first`, `first + spacing`, ... up to and including the latest anchor at
/// or before `last_time - horizon`. A history shorter than the horizon (or a non-positive
/// spacing, which no sane plan has) yields no anchors.
#[must_use]
pub fn anchors(plan: &AnchorPlan, last_time: i64) -> Vec<i64> {
    if plan.spacing <= 0 {
        return Vec::new();
    }
    let Some(cutoff) = last_time.checked_sub(plan.horizon) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut a = plan.first;
    while a <= cutoff {
        out.push(a);
        match a.checked_add(plan.spacing) {
            Some(next) => a = next,
            None => break,
        }
    }
    out
}

/// The fixed backward feature windows of this slice: `(name, look-back in seconds)`, `None`
/// meaning all history.
const BACKWARD_WINDOWS: [(&str, Option<i64>); 4] = [
    ("all", None),
    ("90d", Some(90 * 86_400)),
    ("30d", Some(30 * 86_400)),
    ("7d", Some(7 * 86_400)),
];

/// The per-window feature aggregates, in output order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WinAgg {
    Count,
    Sum,
    Avg,
    Min,
    Max,
}

impl WinAgg {
    fn name(self) -> &'static str {
        match self {
            WinAgg::Count => "count",
            WinAgg::Sum => "sum",
            WinAgg::Avg => "avg",
            WinAgg::Min => "min",
            WinAgg::Max => "max",
        }
    }

    fn pick(self, v: AggValue) -> f64 {
        match self {
            WinAgg::Count => v.count,
            WinAgg::Sum => v.sum,
            WinAgg::Avg => v.avg(),
            WinAgg::Min => v.min,
            WinAgg::Max => v.max,
        }
    }

    /// The `WinAgg` a query aggregation asks for (its column is resolved elsewhere).
    fn of_agg(agg: &Agg) -> Self {
        match agg {
            Agg::Count(_) => WinAgg::Count,
            Agg::Sum(_) => WinAgg::Sum,
            Agg::Avg(_) => WinAgg::Avg,
            Agg::Min(_) => WinAgg::Min,
            Agg::Max(_) => WinAgg::Max,
        }
    }

    const ALL: [WinAgg; 5] = [
        WinAgg::Count,
        WinAgg::Sum,
        WinAgg::Avg,
        WinAgg::Min,
        WinAgg::Max,
    ];
}

/// The running window aggregate over one entity's child rows. An empty window aggregates to
/// zero — count 0 and sum/min/max/avg 0.0 — the zero-fill an entity with no child rows gets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct AggValue {
    count: f64,
    sum: f64,
    min: f64,
    max: f64,
}

impl AggValue {
    /// The mean, 0 for an empty window.
    fn avg(&self) -> f64 {
        if self.count > 0.0 {
            self.sum / self.count
        } else {
            0.0
        }
    }

    /// The number a query aggregation reads out of this aggregate.
    fn of(&self, agg: &Agg) -> f64 {
        WinAgg::of_agg(agg).pick(*self)
    }
}

/// One condition resolved to the table, edge and data column its aggregation reads.
struct ResolvedCond<'a> {
    cond: &'a Condition,
    table: usize,
    /// Position of the edge in the needed-edge list of [`training_table`].
    slot: usize,
    /// The data column position, `None` for `COUNT` over `table.*`.
    data_col: Option<usize>,
}

/// Resolve a condition's aggregation to its table, edge and data column, checking the table and
/// column against the schema, the column kind against the aggregation, and the edge to the
/// entity table. The query text was already validated by
/// [`parse`](crate::pquery::query::parse); a hand-built query that skips it is caught here.
fn resolve_condition<'a>(
    schema: &Schema,
    cond: &'a Condition,
    entity_table_name: &str,
) -> Result<ResolvedCond<'a>, QueryError> {
    let fqn = cond.agg.column_fqn();
    let bad = |reason: String| QueryError::BadSchema { reason };
    let (table_name, column) = split_fqn(fqn)
        .ok_or_else(|| bad(format!("aggregation column '{fqn}' is not table.column")))?;
    let ti = schema.table_index(table_name).ok_or_else(|| {
        bad(format!(
            "the query aggregates '{table_name}', which the schema does not define"
        ))
    })?;
    let edge = schema
        .edge_index(table_name, entity_table_name)
        .ok_or_else(|| QueryError::MissingEdge {
            src_table: table_name.to_string(),
            dst_table: entity_table_name.to_string(),
        })?;
    let data_col = if column == "*" {
        if cond.agg.reads_column() {
            return Err(bad(format!("'{fqn}': table.* is only valid with COUNT")));
        }
        None
    } else {
        let ci = schema.column_index(ti, column).ok_or_else(|| {
            bad(format!(
                "the query aggregates '{fqn}', which the schema does not define"
            ))
        })?;
        if cond.agg.reads_column() && schema.tables[ti].columns[ci].kind != ColumnKind::Numeric {
            return Err(bad(format!(
                "'{fqn}' is not numeric; SUM/AVG/MIN/MAX need a numeric column"
            )));
        }
        schema.numeric_data_pos(ti, column)
    };
    Ok(ResolvedCond {
        cond,
        table: ti,
        slot: edge,
        data_col,
    })
}

/// A row-level feature: the entity's own column value, a backward-window aggregate over one
/// edge's child rows, or one of the gated families' values (the path family's columns are
/// filled by the per-anchor pass, not here).
enum FeatureSource {
    /// The entity's own numeric column, taken as-is (static in this slice).
    Entity { data_col: usize },
    /// `slot` indexes the needed-edge list; `back` is the look-back in seconds (`None` = all
    /// history).
    EdgeAgg {
        slot: usize,
        data_col: usize,
        back: Option<i64>,
        agg: WinAgg,
    },
    /// The number of the edge's child rows inside the window; no child column is read.
    EdgeRows { slot: usize, back: Option<i64> },
    /// The entity's age at the anchor, `(a - entity time) / 86400`.
    Age,
    /// Days since the latest (`latest`) or earliest child row at or before the anchor, all
    /// history; `-1.0` when there is none.
    Recency { slot: usize, latest: bool },
    /// A two-hop path column, filled by the per-anchor pass over the grandchild table.
    Path,
}

struct FeatureSpec {
    name: String,
    source: FeatureSource,
}

/// One window of one two-hop path pair: the look-back, the window's rows_count column
/// (also the first-touch marker the min/max accumulations read), and the aggregate
/// columns as `(aggregate, numeric grandchild column, output column)` triples.
struct PathWindow {
    back: Option<i64>,
    rows_fi: usize,
    aggs: Vec<(WinAgg, usize, usize)>,
}

/// One two-hop path pair: a grandchild table reached through its edge `gei` into the
/// child table of needed slot `c_slot`, with one [`PathWindow`] per backward window and
/// the `(rows_count, sum, avg)` output columns the avg fixup reads.
struct PathPair {
    g_table: usize,
    gei: usize,
    c_slot: usize,
    windows: Vec<PathWindow>,
    fixups: Vec<(usize, usize, usize)>,
}

/// Check one table's data against its definition: row counts agree across times, keys, columns
/// and every outgoing edge's foreign keys.
fn check_shape(schema: &Schema, tables: &Tables, ti: usize) -> Result<(), QueryError> {
    let name = schema
        .tables
        .get(ti)
        .map(|d| d.name.clone())
        .ok_or_else(|| QueryError::BadSchema {
            reason: format!("table index {ti} out of range"),
        })?;
    let td = tables
        .tables
        .get(ti)
        .ok_or_else(|| QueryError::BadTableData {
            table: name.clone(),
            reason: "no TableData for this schema table".to_string(),
        })?;
    let n = td.keys.len();
    if let Some(ts) = &td.times
        && ts.len() != n
    {
        return Err(QueryError::BadTableData {
            table: name,
            reason: format!("{} times for {} keys", ts.len(), n),
        });
    }
    let ncols = schema.numeric_columns(ti).len();
    if td.columns.len() != ncols {
        return Err(QueryError::BadTableData {
            table: name.clone(),
            reason: format!(
                "{} data columns for {} numeric columns in the schema",
                td.columns.len(),
                ncols
            ),
        });
    }
    for (j, col) in td.columns.iter().enumerate() {
        if col.len() != n {
            return Err(QueryError::BadTableData {
                table: name.clone(),
                reason: format!("data column {j} has {} values for {} keys", col.len(), n),
            });
        }
    }
    for (ei, e) in schema.edges.iter().enumerate() {
        if schema.table_index(&e.src_table) == Some(ti) {
            match td.fkeys.get(&ei) {
                Some(v) if v.len() == n => {}
                Some(v) => {
                    return Err(QueryError::BadTableData {
                        table: name,
                        reason: format!(
                            "edge {ei} (fkey '{}') has {} foreign keys for {} keys",
                            e.fkey,
                            v.len(),
                            n
                        ),
                    });
                }
                None => {
                    return Err(QueryError::BadTableData {
                        table: name,
                        reason: format!("no foreign keys for edge {ei} (fkey '{}')", e.fkey),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Saturating `i128` → `i64` for a window bound: a bound past the representable epoch range
/// clamps to it, which decides `lo < t <= hi` against every real event time the same way —
/// event times are `i64`, so only a bound beyond `i64::MIN`/`i64::MAX` itself could disagree,
/// at the exact ends.
///
/// Cost: O(1) time, O(1) space.
fn sat_i64(v: i128) -> i64 {
    match i64::try_from(v) {
        Ok(x) => x,
        Err(_) if v > 0 => i64::MAX,
        Err(_) => i64::MIN,
    }
}

/// The window aggregate over one entity's links: [`Links::window`] cuts the parent's row to
/// the positions with `lo < time <= hi` (two bisections over the time-ascending row), and the
/// fold reads each position's child row value. An empty window aggregates to zero — count 0
/// and sum/min/max/avg 0.0 — the zero-fill an entity with no child rows gets.
///
/// Cost: O(log k_p) time to cut plus O(m) to fold, m the links inside the window; O(1) space.
fn aggregate_links(
    links: &Links,
    parent: u32,
    lo: Option<i64>,
    hi: i64,
    values: Option<&[f64]>,
) -> AggValue {
    let w = links.window(parent, lo, hi);
    let mut out = AggValue {
        count: 0.0,
        sum: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };
    if w.is_empty() {
        out.min = 0.0;
        out.max = 0.0;
        return out;
    }
    // `w` is relative to the row's start and `offsets[parent]` is that start; a non-empty
    // window implies the parent names a row, so the indexing below is in range. `u32 as
    // usize` is exact: a link count or row position never exceeds the pointer width.
    let base = links.offsets[parent as usize] as usize;
    for i in w {
        let row = links.child[base + i] as usize;
        out.count += 1.0;
        if let Some(v) = values {
            let x = v[row];
            out.sum += x;
            out.min = out.min.min(x);
            out.max = out.max.max(x);
        }
    }
    out
}

/// The window aggregate for one condition at one anchor for one entity: the condition's
/// aggregation over its table's links to the entity inside the condition's window around
/// `anchor` — `lo < t <= hi`, computed in `i128` and saturated by [`sat_i64`].
///
/// Cost: [`aggregate_links`]'s.
fn eval_condition(
    links: &Links,
    parent: u32,
    values: Option<&[f64]>,
    cond: &Condition,
    anchor: i64,
) -> AggValue {
    let Window { start, end, unit } = cond.window;
    let unit = i128::from(unit.seconds());
    let lo = if start == ALL_HISTORY {
        None
    } else {
        Some(sat_i64(i128::from(anchor) + i128::from(start) * unit))
    };
    let hi = sat_i64(i128::from(anchor) + i128::from(end) * unit);
    aggregate_links(links, parent, lo, hi, values)
}

/// Which feature families the builder emits. The default is the pair the slice started
/// with — the entity's own columns and the per-edge window aggregates; the four added
/// families are opt-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSet {
    /// The entity table's own numeric columns, taken as-is.
    pub entity: bool,
    /// Per edge into the entity table: the five window aggregates over each numeric child
    /// column.
    pub child: bool,
    /// Per edge into the entity table: the number of child rows inside each window.
    pub child_rows: bool,
    /// One column: the entity's age at the anchor, `(a - entity time) / 86400`.
    pub age: bool,
    /// Per edge into the entity table: the days since the latest and earliest child row,
    /// over all history, `-1.0` when there is none at or before the anchor.
    pub recency: bool,
    /// Per pair of edges (grandchild -> child -> entity) and window: the grandchild row
    /// count and the five aggregates over each numeric grandchild column, attributed to
    /// the entity owning the child row.
    pub path: bool,
}

impl Default for FeatureSet {
    fn default() -> Self {
        Self {
            entity: true,
            child: true,
            child_rows: false,
            age: false,
            recency: false,
            path: false,
        }
    }
}

/// The labelled training table one query denotes: one row per (entity, anchor) that passes the
/// entity filter.
///
/// The anchor times run over the whole dataset's history (`last_time` is the maximum time in
/// `tables`, so the plan must place no anchor within `horizon` of it); each anchor gets its
/// [`SplitStage`] by time. Rows appear in entity order (the entity table's key order), anchors
/// ascending within an entity. Feature order: the entity table's numeric columns in schema
/// order, then per edge (schema order) per fixed backward window (all, 90d, 30d, 7d) per
/// numeric child column (schema order) the five aggregates count, sum, avg, min, max.
///
/// Cost: one link-store build per edge (Θ(child rows + parents)), then per entity and anchor
/// each window costs O(log k_p) to cut plus O(m) to fold (m its links) — O(entities × anchors
/// × Σ_edges(log k_p · windows + Σ window links)) time and O(child rows + rows × features)
/// space. The oracle scan this replaces is O(entities × anchors × Σ_edges k_p · windows).
///
/// # Errors
///
/// [`QueryError`] for a degenerate [`AnchorPlan`], a query that does not fit the schema, or
/// table data that does not line up with its definition.
pub fn training_table(
    schema: &Schema,
    tables: &Tables,
    query: &PredictiveQuery,
    plan: &AnchorPlan,
) -> Result<TrainingTable, QueryError> {
    training_table_with(schema, tables, query, plan, &FeatureSet::default())
}

/// [`training_table`] with a [`FeatureSet`]: the same rows, labels and stages, with the
/// feature families a flag switches on added to (or dropped from) the output. Families
/// emit in `entity, child, child_rows, age, recency, path` order, each only when its flag
/// is on, all at the anchor like the rest of the builder's windows (`lo < t <= a`).
///
/// `child_rows` adds, per edge into the entity table, the number of child rows inside each
/// window (`<child>.rows_count_<window>`) — the count a child table without numeric
/// columns is missing from the `child` family. `age` adds one column, the entity's age at
/// the anchor in days (`<entity>_age_days`). `recency` adds, per edge, the days since the
/// latest and earliest child row over all history
/// (`<child>.since_last_days`, `<child>.since_first_days`), `-1.0` when the entity has no
/// child row at or before the anchor. `path` adds, per pair of edges (grandchild `g` with
/// a foreign key into child `c`, `c` with a foreign key into the entity table) and window,
/// the grandchild row count and the five aggregates over each numeric grandchild column
/// (`<g>.via_<c>.rows_count_<window>`, `<g>.via_<c>.<column>_<agg>_<window>`), attributed
/// to the entity owning the child row: a grandchild row counts when its time is inside the
/// window and its child row's time is at or before the anchor. A grandchild edge whose
/// child table is untimed, or whose child table has no edge into the entity table, is
/// skipped.
///
/// A switched-on family whose tables need their times — `child`, `child_rows` and
/// `recency` the child tables', `age` the entity table's, `path` the grandchild tables' —
/// returns [`QueryError::MissingTimeColumn`] for the first untimed one, the same error the
/// builder has always returned.
///
/// All of [`training_table`]'s documentation applies unchanged: the errors, the row
/// order, the anchor plan, the label, the windows.
pub fn training_table_with(
    schema: &Schema,
    tables: &Tables,
    query: &PredictiveQuery,
    plan: &AnchorPlan,
    features: &FeatureSet,
) -> Result<TrainingTable, QueryError> {
    if plan.spacing <= 0 {
        return Err(QueryError::BadAnchorPlan {
            reason: format!("the spacing {} is not positive", plan.spacing),
        });
    }
    if plan.horizon < 0 {
        return Err(QueryError::BadAnchorPlan {
            reason: format!("the horizon {} is negative", plan.horizon),
        });
    }
    check_fractions(plan.train_fraction, plan.valid_fraction)?;

    let entity_name = query.entity_table.as_str();
    let eti = schema
        .table_index(entity_name)
        .ok_or_else(|| QueryError::BadSchema {
            reason: format!("the entity table '{entity_name}' is not in the schema"),
        })?;
    check_shape(schema, tables, eti)?;
    let etd = &tables.tables[eti];

    // Resolve the target and the filter; every aggregated table must be temporal, or its
    // windows are meaningless.
    let t = resolve_condition(schema, query.target.condition(), entity_name)?;
    if tables.tables[t.table].times.is_none() {
        return Err(QueryError::MissingTimeColumn {
            table: schema.tables[t.table].name.clone(),
        });
    }
    let f = match &query.entity_filter {
        Some(c) => {
            let r = resolve_condition(schema, c, entity_name)?;
            if tables.tables[r.table].times.is_none() {
                return Err(QueryError::MissingTimeColumn {
                    table: schema.tables[r.table].name.clone(),
                });
            }
            Some(r)
        }
        None => None,
    };

    // The edges that feed features: every edge pointing at the entity table, in schema order.
    // Their child tables must be temporal too — a feature window over an untimed table would
    // read rows that did not exist at the anchor.
    let mut needed: Vec<(usize, usize)> = Vec::new(); // (edge index, child table index)
    let mut specs: Vec<FeatureSpec> = Vec::new();
    if features.entity {
        for (pos, &col) in schema.numeric_columns(eti).iter().enumerate() {
            let col_name = &schema.tables[eti].columns[col].name;
            specs.push(FeatureSpec {
                name: format!("{entity_name}.{col_name}"),
                source: FeatureSource::Entity { data_col: pos },
            });
        }
    }
    for (ei, edge) in schema.edges.iter().enumerate() {
        if edge.dst_table != entity_name {
            continue;
        }
        let cti = schema
            .table_index(&edge.src_table)
            .ok_or_else(|| QueryError::BadSchema {
                reason: format!(
                    "edge {ei} references the unknown table '{}'",
                    edge.src_table
                ),
            })?;
        check_shape(schema, tables, cti)?;
        if (features.child || features.child_rows || features.recency)
            && tables.tables[cti].times.is_none()
        {
            return Err(QueryError::MissingTimeColumn {
                table: schema.tables[cti].name.clone(),
            });
        }
        let slot = needed.len();
        needed.push((ei, cti));
        if !features.child {
            continue;
        }
        let child_name = &schema.tables[cti].name;
        let ncols: Vec<&str> = schema
            .numeric_columns(cti)
            .iter()
            .map(|&c| schema.tables[cti].columns[c].name.as_str())
            .collect();
        for (wname, back) in BACKWARD_WINDOWS {
            for (data_col, col_name) in ncols.iter().enumerate() {
                for agg in WinAgg::ALL {
                    specs.push(FeatureSpec {
                        name: format!("{child_name}.{col_name}_{}_{}", agg.name(), wname),
                        source: FeatureSource::EdgeAgg {
                            slot,
                            data_col,
                            back,
                            agg,
                        },
                    });
                }
            }
        }
    }

    // The added families, in emission order after `entity` and `child`: per-edge row
    // counts, the entity's age, per-edge recency, then the two-hop paths. The path
    // columns are placeholders until the per-anchor pass below the row loop fills them.
    if features.child_rows {
        for (slot, &(_, cti)) in needed.iter().enumerate() {
            let child_name = &schema.tables[cti].name;
            for (wname, back) in BACKWARD_WINDOWS {
                specs.push(FeatureSpec {
                    name: format!("{child_name}.rows_count_{wname}"),
                    source: FeatureSource::EdgeRows { slot, back },
                });
            }
        }
    }
    if features.age {
        if etd.times.is_none() {
            return Err(QueryError::MissingTimeColumn {
                table: entity_name.to_string(),
            });
        }
        specs.push(FeatureSpec {
            name: format!("{entity_name}_age_days"),
            source: FeatureSource::Age,
        });
    }
    if features.recency {
        for (slot, &(_, cti)) in needed.iter().enumerate() {
            let child_name = &schema.tables[cti].name;
            for (latest, suffix) in [(true, "since_last_days"), (false, "since_first_days")] {
                specs.push(FeatureSpec {
                    name: format!("{child_name}.{suffix}"),
                    source: FeatureSource::Recency { slot, latest },
                });
            }
        }
    }
    let mut path_pairs: Vec<PathPair> = Vec::new();
    if features.path {
        for (slot, &(_, cti)) in needed.iter().enumerate() {
            // The path window cuts grandchild rows off at the anchor through the child
            // row's time, so an untimed child table skips the pair.
            if tables.tables[cti].times.is_none() {
                continue;
            }
            let c_name = schema.tables[cti].name.as_str();
            for (gei, gedge) in schema.edges.iter().enumerate() {
                if gedge.dst_table != c_name {
                    continue;
                }
                let gti = schema
                    .table_index(&gedge.src_table)
                    .ok_or_else(|| QueryError::BadSchema {
                        reason: format!(
                            "edge {gei} references the unknown table '{}'",
                            gedge.src_table
                        ),
                    })?;
                check_shape(schema, tables, gti)?;
                if tables.tables[gti].times.is_none() {
                    return Err(QueryError::MissingTimeColumn {
                        table: schema.tables[gti].name.clone(),
                    });
                }
                let g_name = &schema.tables[gti].name;
                let g_ncols: Vec<&str> = schema
                    .numeric_columns(gti)
                    .iter()
                    .map(|&c| schema.tables[gti].columns[c].name.as_str())
                    .collect();
                let mut windows: Vec<PathWindow> = Vec::new();
                let mut fixups: Vec<(usize, usize, usize)> = Vec::new();
                for (wname, back) in BACKWARD_WINDOWS {
                    let rows_fi = specs.len();
                    specs.push(FeatureSpec {
                        name: format!("{g_name}.via_{c_name}.rows_count_{wname}"),
                        source: FeatureSource::Path,
                    });
                    let mut aggs: Vec<(WinAgg, usize, usize)> = Vec::new();
                    for (dc, col_name) in g_ncols.iter().enumerate() {
                        let mut sum_fi = None;
                        let mut avg_fi = None;
                        for agg in WinAgg::ALL {
                            let fi = specs.len();
                            specs.push(FeatureSpec {
                                name: format!(
                                    "{g_name}.via_{c_name}.{col_name}_{}_{}",
                                    agg.name(),
                                    wname
                                ),
                                source: FeatureSource::Path,
                            });
                            match agg {
                                WinAgg::Sum => sum_fi = Some(fi),
                                WinAgg::Avg => avg_fi = Some(fi),
                                _ => {}
                            }
                            aggs.push((agg, dc, fi));
                        }
                        fixups.push((
                            rows_fi,
                            sum_fi.expect("the sum column was just built"),
                            avg_fi.expect("the avg column was just built"),
                        ));
                    }
                    windows.push(PathWindow {
                        back,
                        rows_fi,
                        aggs,
                    });
                }
                path_pairs.push(PathPair {
                    g_table: gti,
                    gei,
                    c_slot: slot,
                    windows,
                    fixups,
                });
            }
        }
    }

    // The target and filter edges are edges into the entity table, so they are already in
    // `needed`; find their slots.
    let slot_of = |edge: usize| -> Result<usize, QueryError> {
        needed
            .iter()
            .position(|&(ei, _)| ei == edge)
            .ok_or_else(|| QueryError::BadSchema {
                reason: format!("edge {edge} does not point at the entity table"),
            })
    };
    let t = ResolvedCond {
        slot: slot_of(t.slot)?,
        ..t
    };
    let f = match f {
        Some(r) => Some(ResolvedCond {
            slot: slot_of(r.slot)?,
            ..r
        }),
        None => None,
    };

    // One link store per needed edge: the child rows linked to their entity (the parent) in
    // the CSR form `apeiron::map::hashtrinity::link` cuts at an anchor. A link's `child` value
    // is its row position in the child table, so a window's positions read the child rows
    // directly. Parents run to the highest foreign key present; an entity key above it has no
    // links, and `Links::window` reads that as an empty row.
    let mut links: Vec<Links> = Vec::with_capacity(needed.len());
    for &(ei, cti) in &needed {
        let td = &tables.tables[cti];
        let fks = td.fkeys.get(&ei).ok_or_else(|| QueryError::BadTableData {
            table: schema.tables[cti].name.clone(),
            reason: format!("no foreign keys for edge {ei}"),
        })?;
        let Some(times) = td.times.as_deref() else {
            return Err(QueryError::MissingTimeColumn {
                table: schema.tables[cti].name.clone(),
            });
        };
        let n_parents = fks.iter().copied().max().map_or(0, |m| m as usize + 1);
        let built = links_build(fks, times, n_parents).map_err(|e| QueryError::BadTableData {
            table: schema.tables[cti].name.clone(),
            reason: format!("the link build refused: {e:?}"),
        })?;
        links.push(built);
    }

    // The plan's anchors run over the dataset's whole history.
    let mut last_time: Option<i64> = None;
    for td in &tables.tables {
        if let Some(ts) = &td.times {
            for &t in ts {
                last_time = Some(last_time.map_or(t, |m: i64| m.max(t)));
            }
        }
    }
    let last_time = last_time.ok_or_else(|| QueryError::MissingTimeColumn {
        table: schema.tables[t.table].name.clone(),
    })?;
    let anchor_times = anchors(plan, last_time);
    let stages = plan.stages(&anchor_times)?;

    let mut out = TrainingTable {
        // Every column reserves its row bound up front: entities x anchors. The columns
        // fill in lockstep (one push each per row), so per-column growth doubling would
        // otherwise hold up to twice the emitted length in capacity across the whole
        // loop — on rel-stack c2-all4 that slack was ~5 GiB on top of a ~5 GiB table,
        // and both desktop runs crossed their ceiling inside the row loop. The bound is
        // exact when no entity filter drops rows; a filter only leaves the columns
        // over-reserved, never past the growth slack it replaces. Push order and values
        // are unchanged.
        columns: (0..specs.len())
            .map(|_| Vec::with_capacity(etd.keys.len().saturating_mul(anchor_times.len())))
            .collect(),
        feature_names: specs.iter().map(|s| s.name.clone()).collect(),
        ..TrainingTable::default()
    };

    let et_times = etd.times.as_deref();
    // The path family's bookkeeping: the rows of each anchor. The per-anchor pass below
    // the row loop walks them for its avg fixups, and fills and clears its reused
    // key -> output row map with them; no per-(entity, anchor) matrix is kept.
    let mut rows_at: Vec<Vec<usize>> = if features.path {
        vec![Vec::new(); anchor_times.len()]
    } else {
        Vec::new()
    };

    for (ent_row, &key) in etd.keys.iter().enumerate() {
        for (ai, &a) in anchor_times.iter().enumerate() {
            // The filter: an entity that fails it at this anchor contributes no row.
            if let Some(fr) = &f {
                let values = fr
                    .data_col
                    .map(|dc| tables.tables[fr.table].columns[dc].as_slice());
                let v = eval_condition(&links[fr.slot], key, values, fr.cond, a);
                if !fr.cond.op.eval(v.of(&fr.cond.agg), fr.cond.constant) {
                    continue;
                }
            }
            let row_i = out.y.len();

            // The label over the forward window.
            let values = t
                .data_col
                .map(|dc| tables.tables[t.table].columns[dc].as_slice());
            let tv = eval_condition(&links[t.slot], key, values, t.cond, a);
            let y = match &query.target {
                Target::Numeric(_) => tv.of(&t.cond.agg),
                Target::Binary(c) => {
                    if c.op.eval(tv.of(&c.agg), c.constant) {
                        1.0
                    } else {
                        0.0
                    }
                }
            };

            // The features.
            for (fi, spec) in specs.iter().enumerate() {
                let v = match &spec.source {
                    FeatureSource::Entity { data_col } => etd.columns[*data_col][ent_row],
                    FeatureSource::EdgeAgg {
                        slot,
                        data_col,
                        back,
                        agg,
                    } => {
                        let (_, cti) = needed[*slot];
                        let values = tables.tables[cti].columns[*data_col].as_slice();
                        let lo = back.map(|s| sat_i64(i128::from(a) - i128::from(s)));
                        agg.pick(aggregate_links(&links[*slot], key, lo, a, Some(values)))
                    }
                    FeatureSource::EdgeRows { slot, back } => {
                        let lo = back.map(|s| sat_i64(i128::from(a) - i128::from(s)));
                        aggregate_links(&links[*slot], key, lo, a, None).count
                    }
                    FeatureSource::Age => {
                        let ts = et_times.expect("entity times checked when the age family is on");
                        (a.saturating_sub(ts[ent_row])) as f64 / 86_400.0
                    }
                    FeatureSource::Recency { slot, latest } => {
                        let l = &links[*slot];
                        let w = l.window(key, None, a);
                        if w.is_empty() {
                            -1.0
                        } else {
                            let (_, cti) = needed[*slot];
                            let times = tables.tables[cti]
                                .times
                                .as_deref()
                                .expect("child times checked when the recency family is on");
                            let base = l.offsets[key as usize] as usize;
                            let pos = if *latest {
                                base + w.end - 1
                            } else {
                                base + w.start
                            };
                            (a.saturating_sub(times[l.child[pos] as usize])) as f64 / 86_400.0
                        }
                    }
                    // The path columns are placeholders here; the per-anchor pass below
                    // the row loop fills them.
                    FeatureSource::Path => 0.0,
                };
                out.columns[fi].push(v);
            }

            out.y.push(y);
            out.stage.push(stages[ai]);
            out.entities.push(key);
            out.anchors.push(a);
            if features.path {
                rows_at[ai].push(row_i);
            }
        }
    }

    // The path family: one pass over each grandchild table per anchor. Every grandchild
    // row inside a window finds its child row through its own foreign key and through it
    // the entity through the child row's — unless the child row is hidden at the anchor
    // (its time above it), its foreign key dangles, or the entity has no row there
    // (filtered out), in which case it counts for nobody. The grandchild rows are visited
    // in table order, so the f64 sums match a plain scan's bit for bit.
    if features.path {
        let max_key = etd.keys.iter().copied().max().map_or(0, |m| m as usize);
        // The output row of the entity that owns a key, reused per anchor: `rows_at[ai]`
        // lists anchor `ai`'s rows in entity order, one per entity row, so the fill is a
        // function, and only this anchor's cells are ever read. The old bookkeeping was
        // an entity x anchor matrix holding one 8-byte cell per (entity, anchor) pair
        // for the same reads.
        let mut row_of_key: Vec<usize> = vec![usize::MAX; max_key + 1];
        let pos_of_key: Vec<Vec<u32>> = needed
            .iter()
            .map(|&(_, cti)| {
                let td = &tables.tables[cti];
                let m = td.keys.iter().copied().max().map_or(0, |mm| mm as usize);
                let mut p = vec![u32::MAX; m + 1];
                for (r, &k) in td.keys.iter().enumerate() {
                    p[k as usize] = u32::try_from(r).expect("child rows fit u32");
                }
                p
            })
            .collect();
        for (ai, &a) in anchor_times.iter().enumerate() {
            for &row in &rows_at[ai] {
                row_of_key[out.entities[row] as usize] = row;
            }
            for pair in &path_pairs {
                let gtd = &tables.tables[pair.g_table];
                let g_times = gtd
                    .times
                    .as_deref()
                    .expect("grandchild times checked when the path family is on");
                let g_fks = &gtd.fkeys[&pair.gei];
                let g_cols: Vec<&[f64]> = gtd.columns.iter().map(|c| c.as_slice()).collect();
                let (cei, cti) = needed[pair.c_slot];
                let ctd = &tables.tables[cti];
                let c_times = ctd
                    .times
                    .as_deref()
                    .expect("the pair's child table is timed");
                let c_fks = &ctd.fkeys[&cei];
                let pos_of = &pos_of_key[pair.c_slot];
                for r in 0..gtd.keys.len() {
                    let t = g_times[r];
                    if t > a {
                        continue; // every window's right end is the anchor
                    }
                    let Some(&c_pos) = pos_of.get(g_fks[r] as usize) else {
                        continue; // a dangling foreign key owns no child row
                    };
                    if c_pos == u32::MAX || c_times[c_pos as usize] > a {
                        continue;
                    }
                    let Some(&row) = row_of_key.get(c_fks[c_pos as usize] as usize) else {
                        continue; // a dangling entity key owns no entity
                    };
                    if row == usize::MAX {
                        continue;
                    }
                    for w in &pair.windows {
                        if let Some(s) = w.back {
                            if t <= sat_i64(i128::from(a) - i128::from(s)) {
                                continue;
                            }
                        }
                        let seen = out.columns[w.rows_fi][row];
                        out.columns[w.rows_fi][row] = seen + 1.0;
                        for &(agg, dc, fi) in &w.aggs {
                            let x = g_cols[dc][r];
                            let v = out.columns[fi][row];
                            out.columns[fi][row] = match agg {
                                WinAgg::Count => v + 1.0,
                                WinAgg::Sum => v + x,
                                WinAgg::Min => {
                                    if seen == 0.0 { x } else { v.min(x) }
                                }
                                WinAgg::Max => {
                                    if seen == 0.0 { x } else { v.max(x) }
                                }
                                WinAgg::Avg => v, // fixed up below, sum over count
                            };
                        }
                    }
                }
                for &(rows_fi, sum_fi, avg_fi) in &pair.fixups {
                    for &row in &rows_at[ai] {
                        let cnt = out.columns[rows_fi][row];
                        out.columns[avg_fi][row] = if cnt > 0.0 {
                            out.columns[sum_fi][row] / cnt
                        } else {
                            0.0
                        };
                    }
                }
            }
            for &row in &rows_at[ai] {
                row_of_key[out.entities[row] as usize] = usize::MAX;
            }
        }
    }

    Ok(out)
}

/// The training table a query and an anchor plan produce from a schema and its tables.
#[derive(Clone, Debug, Default)]
pub struct TrainingTable {
    /// Column-major feature values, parallel to [`TrainingTable::feature_names`].
    pub columns: Vec<Vec<f64>>,
    /// The label of each row: the raw aggregation value for a
    /// [`Target::Numeric`](crate::pquery::query::Target) query, 1.0/0.0 for a
    /// [`Target::Binary`](crate::pquery::query::Target) one.
    pub y: Vec<f64>,
    /// One name per feature column, in column order.
    pub feature_names: Vec<String>,
    /// The [`SplitStage`] of each row, from its anchor's position in the plan.
    pub stage: Vec<SplitStage>,
    /// The entity key of each row.
    pub entities: Vec<u32>,
    /// The anchor time of each row, in seconds since the epoch.
    pub anchors: Vec<i64>,
}

impl TrainingTable {
    /// The number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.y.len()
    }
}

/// Bin a training table's columns straight into the training and validation vectors: per
/// column, quantile edges fit on the column's training rows
/// ([`fit_quantile_edges`](crate::fit_quantile_edges)), then the train rows binned in
/// `train_idx` order and the valid rows in `valid_idx` order with those edges
/// ([`apply_quantile_edges`](crate::apply_quantile_edges)), then the raw column released —
/// on return every `columns[f]` is empty. This is the counted-run contract of
/// `examples/h2h_arm`: `apply_quantile_edges` maps each value on its own, so the two
/// vectors are the plain two-step path's (bin every row with the same edges, then slice
/// the stages out) with the rows of no other stage materialised.
#[must_use]
pub fn binned_train_valid(
    columns: &mut [Vec<f64>],
    train_idx: &[usize],
    valid_idx: &[usize],
    n_bins: u32,
) -> (Vec<Vec<f64>>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut edges = Vec::with_capacity(columns.len());
    let mut train_bins = Vec::with_capacity(columns.len());
    let mut valid_bins = Vec::with_capacity(columns.len());
    for col in columns.iter_mut() {
        let train_col: Vec<f64> = train_idx.iter().map(|&i| col[i]).collect();
        let e = crate::fit_quantile_edges(&train_col, n_bins);
        train_bins.push(crate::apply_quantile_edges(&train_col, &e));
        let valid_col: Vec<f64> = valid_idx.iter().map(|&i| col[i]).collect();
        valid_bins.push(crate::apply_quantile_edges(&valid_col, &e));
        edges.push(e);
        std::mem::take(col);
    }
    (edges, train_bins, valid_bins)
}

// ─── Oracle (tests only) ────────────────────────────────────────────────────────

/// The test oracle: aggregate the candidate rows by a plain scan, keeping those with
/// `lo < t <= hi` (`lo` of `None` is all history). O(rows) time, O(1) space. Bounds are `i128`
/// so no window arithmetic can overflow.
#[cfg(test)]
fn aggregate_naive(
    rows: &[usize],
    times: &[i64],
    values: Option<&[f64]>,
    lo: Option<i128>,
    hi: i128,
) -> AggValue {
    let mut out = AggValue {
        count: 0.0,
        sum: 0.0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };
    for &r in rows {
        let t = i128::from(times[r]);
        if lo.is_some_and(|l| t <= l) || t > hi {
            continue;
        }
        out.count += 1.0;
        if let Some(v) = values {
            let x = v[r];
            out.sum += x;
            out.min = out.min.min(x);
            out.max = out.max.max(x);
        }
    }
    if out.count == 0.0 {
        out.min = 0.0;
        out.max = 0.0;
    }
    out
}

/// The oracle twin of [`eval_condition`]: the same window arithmetic, applied by a plain scan
/// of candidate rows instead of the link store.
#[cfg(test)]
fn eval_condition_naive(
    rows: &[usize],
    times: &[i64],
    values: Option<&[f64]>,
    cond: &Condition,
    anchor: i64,
) -> AggValue {
    let Window { start, end, unit } = cond.window;
    let unit = i128::from(unit.seconds());
    let lo = if start == ALL_HISTORY {
        None
    } else {
        Some(i128::from(anchor) + i128::from(start) * unit)
    };
    let hi = i128::from(anchor) + i128::from(end) * unit;
    aggregate_naive(rows, times, values, lo, hi)
}

// ─── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pquery::query::{ColumnDef, EdgeDef, TableDef, parse};

    const DAY: i64 = 86_400;

    /// customers <- orders (edge 0), plus an unrelated clicks table. Numeric columns first:
    /// customers.age, orders.amount, clicks.ms.
    fn shop() -> Schema {
        Schema {
            tables: vec![
                TableDef {
                    name: "customers".to_string(),
                    primary_key: "customer_id".to_string(),
                    time_column: Some("signup_at".to_string()),
                    columns: vec![
                        ColumnDef {
                            name: "age".to_string(),
                            kind: ColumnKind::Numeric,
                        },
                        ColumnDef {
                            name: "region".to_string(),
                            kind: ColumnKind::Categorical,
                        },
                    ],
                },
                TableDef {
                    name: "orders".to_string(),
                    primary_key: "order_id".to_string(),
                    time_column: Some("ordered_at".to_string()),
                    columns: vec![
                        ColumnDef {
                            name: "amount".to_string(),
                            kind: ColumnKind::Numeric,
                        },
                        ColumnDef {
                            name: "channel".to_string(),
                            kind: ColumnKind::Categorical,
                        },
                    ],
                },
                TableDef {
                    name: "clicks".to_string(),
                    primary_key: "click_id".to_string(),
                    time_column: Some("at".to_string()),
                    columns: vec![ColumnDef {
                        name: "ms".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
            ],
            edges: vec![EdgeDef {
                src_table: "orders".to_string(),
                fkey: "customer_id".to_string(),
                dst_table: "customers".to_string(),
            }],
        }
    }

    /// Three customers; orders at day 1 (10.0, entity 0), day 5 (20.0, entity 0), day 40
    /// (5.0, entity 0), day 10 (100.0, entity 1). Entity 2 has no orders.
    fn shop_tables() -> Tables {
        let mut orders_fkeys = HashMap::new();
        orders_fkeys.insert(0usize, vec![0u32, 0, 0, 1]);
        Tables {
            tables: vec![
                TableData {
                    times: Some(vec![0, DAY, 2 * DAY]),
                    keys: vec![0, 1, 2],
                    columns: vec![vec![40.0, 30.0, 20.0]], // age; region is categorical
                    fkeys: HashMap::new(),
                },
                TableData {
                    times: Some(vec![DAY, 5 * DAY, 40 * DAY, 10 * DAY]),
                    keys: vec![100, 101, 102, 103],
                    columns: vec![vec![10.0, 20.0, 5.0, 100.0]], // amount
                    fkeys: orders_fkeys,
                },
                TableData {
                    times: Some(Vec::new()),
                    keys: Vec::new(),
                    columns: vec![Vec::new()],
                    fkeys: HashMap::new(),
                },
            ],
        }
    }

    fn plan() -> AnchorPlan {
        AnchorPlan {
            horizon: 10 * DAY,
            spacing: 5 * DAY,
            first: 0,
            train_fraction: 0.5,
            valid_fraction: 0.25,
        }
    }

    fn row_at(tt: &TrainingTable, i: usize) -> Vec<f64> {
        tt.columns.iter().map(|c| c[i]).collect()
    }

    /// The query used by most tests, and its hand-worked expectations. Anchors: last_time is
    /// day 40, horizon 10 days, so cutoff is day 30: 0, 5, ..., 30 (7 anchors); stages with
    /// 0.5/0.25 over the 30-day span: 0,5,10,15 Train (train_end 15d), 20 Valid
    /// (valid_end 22.5d), 25,30 Test.
    fn filtered_query() -> (PredictiveQuery, TrainingTable) {
        let schema = shop();
        let q = parse(
            "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH customers.customer_id \
             WHERE COUNT(orders.*, -30, 0, days) > 0",
            &schema,
        )
        .expect("the filtered query must parse");
        let tt = training_table(&schema, &shop_tables(), &q, &plan())
            .expect("the training table must build");
        (q, tt)
    }

    #[test]
    fn hand_built_table_matches_the_arithmetic() {
        let (_q, tt) = filtered_query();

        // Entity 0 passes the filter from anchor day 5 on, entity 1 from day 10 on; entity 2
        // never (no orders). 6 + 5 = 11 rows.
        assert_eq!(tt.n_rows(), 11);
        assert_eq!(tt.entities, vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
        assert_eq!(
            tt.anchors,
            vec![
                5 * DAY,
                10 * DAY,
                15 * DAY,
                20 * DAY,
                25 * DAY,
                30 * DAY,
                10 * DAY,
                15 * DAY,
                20 * DAY,
                25 * DAY,
                30 * DAY
            ]
        );
        assert_eq!(
            tt.stage,
            vec![
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Valid,
                SplitStage::Test,
                SplitStage::Test,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Valid,
                SplitStage::Test,
                SplitStage::Test,
            ]
        );

        // 21 features: customers.age, then 4 windows x 5 aggregates over orders.amount.
        assert_eq!(tt.feature_names.len(), 21);
        assert_eq!(tt.feature_names[0], "customers.age");
        assert_eq!(tt.feature_names[1], "orders.amount_count_all");
        assert_eq!(tt.feature_names[2], "orders.amount_sum_all");
        assert_eq!(tt.feature_names[3], "orders.amount_avg_all");
        assert_eq!(tt.feature_names[4], "orders.amount_min_all");
        assert_eq!(tt.feature_names[5], "orders.amount_max_all");
        assert_eq!(tt.feature_names[16], "orders.amount_count_7d");
        assert_eq!(tt.columns.len(), 21);

        // Labels: entity 0's forward window (a, a+30d] sees the day-40 order from anchor
        // day 10 on (a closed right end at exactly 40 counts — half-open left, closed right);
        // entity 1 never.
        assert_eq!(
            tt.y,
            vec![0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        // Entity 0, anchor 5: two orders (10, 20) inside every window (the 7-day window
        // (day -2, day 5] still holds both).
        assert_eq!(
            row_at(&tt, 0),
            vec![
                40.0, 2.0, 30.0, 15.0, 10.0, 20.0, // all
                2.0, 30.0, 15.0, 10.0, 20.0, // 90d
                2.0, 30.0, 15.0, 10.0, 20.0, // 30d
                2.0, 30.0, 15.0, 10.0, 20.0, // 7d
            ]
        );
        // Entity 0, anchor 10: the 7-day window (day 3, day 10] holds only the day-5 order.
        assert_eq!(
            row_at(&tt, 1),
            vec![
                40.0, 2.0, 30.0, 15.0, 10.0, 20.0, // all
                2.0, 30.0, 15.0, 10.0, 20.0, // 90d
                2.0, 30.0, 15.0, 10.0, 20.0, // 30d
                1.0, 20.0, 20.0, 20.0, 20.0, // 7d
            ]
        );
        // Entity 1, anchor 10: its one order (100.0) is exactly at the anchor — input, so the
        // filter counts it and the 7-day window (day 3, day 10] holds it; the forward label
        // window (day 10, day 40] does not.
        assert_eq!(
            row_at(&tt, 6),
            vec![
                30.0, 1.0, 100.0, 100.0, 100.0, 100.0, // all
                1.0, 100.0, 100.0, 100.0, 100.0, // 90d
                1.0, 100.0, 100.0, 100.0, 100.0, // 30d
                1.0, 100.0, 100.0, 100.0, 100.0, // 7d
            ]
        );
        assert_eq!(tt.y[6], 0.0);
    }

    #[test]
    fn entity_without_children_gets_zero_counts() {
        let schema = shop();
        // No filter: entity 2 (no orders) now contributes rows at every anchor.
        let q = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id",
            &schema,
        )
        .expect("the unfiltered query must parse");
        let tt = training_table(&schema, &shop_tables(), &q, &plan())
            .expect("the training table must build");
        assert_eq!(tt.n_rows(), 21); // 7 anchors x 3 entities
        let zeros = vec![0.0; 20];
        for i in 0..tt.n_rows() {
            if tt.entities[i] == 2 {
                let mut r = row_at(&tt, i);
                assert_eq!(r.remove(0), 20.0, "entity 2's age feature");
                assert_eq!(r, zeros, "every order feature is zero for entity 2");
                assert_eq!(tt.y[i], 0.0, "no orders, no forward count");
            }
        }
    }

    #[test]
    fn numeric_target_label_is_the_raw_value() {
        let schema = shop();
        let q = parse(
            "predict count(orders.*, 0, 30) for each customers.customer_id",
            &schema,
        )
        .expect("the numeric query must parse");
        let tt = training_table(&schema, &shop_tables(), &q, &plan())
            .expect("the training table must build");
        for i in 0..tt.n_rows() {
            let expected = match (tt.entities[i], tt.anchors[i]) {
                // raw forward counts: entity 0 has 2 orders in (day 0, day 30], none in
                // (day 5, day 35], then the day-40 order in every (a, a+30d] for a >= 10;
                // entity 1's day-10 order counts for a in {0, 5}
                (0, 0) => 2.0,
                (0, a) if a == 5 * DAY => 0.0,
                (0, _) => 1.0,
                (1, a) if a < 10 * DAY => 1.0,
                _ => 0.0,
            };
            assert_eq!(
                tt.y[i], expected,
                "row {i} (entity {} anchor {})",
                tt.entities[i], tt.anchors[i]
            );
        }
    }

    #[test]
    fn appending_after_every_anchor_leaves_rows_unchanged() {
        let schema = shop();
        let (q, tt) = filtered_query();

        let mut late = shop_tables();
        // Two rows appended strictly after every original anchor (max 30d), one per entity;
        // the original orders stay, so both entities still pass the filter at the old
        // anchors and the new rows can only reach the new, later anchors.
        {
            let orders = &mut late.tables[1];
            let times = orders.times.as_mut().expect("orders has times");
            times.push(100 * DAY);
            times.push(95 * DAY);
            orders.keys.push(200);
            orders.keys.push(201);
            orders.columns[0].push(999.0);
            orders.columns[0].push(888.0);
            let fks = orders.fkeys.get_mut(&0).expect("edge 0 fkeys");
            fks.push(0);
            fks.push(1);
        }
        let tt2 = training_table(&schema, &late, &q, &plan()).expect("rebuild");

        // The appended rows push last_time (and with it the anchor list and the stage
        // boundaries) out, so compare by (entity, anchor): every original row must reappear
        // with identical features and label.
        assert!(tt2.n_rows() > tt.n_rows(), "new anchors add rows");
        for i in 0..tt.n_rows() {
            let j = (0..tt2.n_rows())
                .find(|&j| tt2.entities[j] == tt.entities[i] && tt2.anchors[j] == tt.anchors[i])
                .unwrap_or_else(|| {
                    panic!(
                        "row (entity {}, anchor {}) vanished",
                        tt.entities[i], tt.anchors[i]
                    )
                });
            assert_eq!(row_at(&tt2, j), row_at(&tt, i), "features of row {i} moved");
            assert_eq!(tt2.y[j], tt.y[i], "label of row {i} moved");
            assert_eq!(tt2.entities[j], tt.entities[i]);
            assert_eq!(tt2.anchors[j], tt.anchors[i]);
        }
    }

    #[test]
    fn changing_label_rows_leaves_features_unchanged() {
        let schema = shop();
        let q = parse(
            "predict sum(orders.amount, 0, 30, days) > 50 for each customers.customer_id",
            &schema,
        )
        .expect("the sum query must parse");
        let tables = shop_tables();
        let tt = training_table(&schema, &tables, &q, &plan()).expect("build");

        // Rewrite the day-40 order's amount (a label row: it sits in forward windows only).
        let mut changed = tables.clone();
        changed.tables[1].columns[0][2] = 500.0;
        let tt2 = training_table(&schema, &changed, &q, &plan()).expect("rebuild");

        assert_eq!(tt2.n_rows(), tt.n_rows());
        for j in 0..tt.columns.len() {
            assert_eq!(tt2.columns[j], tt.columns[j], "feature column {j} moved");
        }
        // Entity 0's label flips where the day-40 order used to be the only summand.
        assert_ne!(tt2.y, tt.y);
        // Row 2 is (entity 0, anchor day 10): the sum over (day 10, day 40] was 5.0, now 500.0.
        assert_eq!(tt.y[2], 0.0);
        assert_eq!(tt2.y[2], 1.0);
    }

    #[test]
    fn appending_before_the_last_anchor_changes_only_that_anchor() {
        let schema = shop();
        let (q, tt) = filtered_query();

        // Entity 1 gains an order exactly at the last anchor (day 30). No earlier anchor's
        // feature window (a-w, a] reaches it (those end at or before a < day 30), but every
        // earlier anchor's forward label window (a, a+30d] contains it, so exactly those
        // labels flip 0 -> 1.
        let mut grown = shop_tables();
        grown.tables[1]
            .times
            .as_mut()
            .expect("orders has times")
            .push(30 * DAY);
        grown.tables[1].keys.push(104);
        grown.tables[1].columns[0].push(7.0);
        grown.tables[1]
            .fkeys
            .get_mut(&0)
            .expect("edge 0 fkeys")
            .push(1);
        let tt2 = training_table(&schema, &grown, &q, &plan()).expect("rebuild");

        assert_eq!(tt2.n_rows(), tt.n_rows(), "anchors are unchanged");
        for i in 0..tt.n_rows() {
            let (entity, anchor) = (tt.entities[i], tt.anchors[i]);
            let at_last = entity == 1 && anchor == 30 * DAY;
            if !at_last {
                assert_eq!(row_at(&tt2, i), row_at(&tt, i), "features of row {i} moved");
            } else {
                assert_ne!(
                    row_at(&tt2, i),
                    row_at(&tt, i),
                    "the day-30 row must change"
                );
                // count_all grew from 1 to 2; count_7d (day 23, day 30] sees the new order.
                assert_eq!(tt2.columns[1][i], 2.0);
                assert_eq!(tt2.columns[16][i], 1.0, "count_7d (day 23, day 30] sees it");
            }
            // The appended order is input at the anchor it sits on, never label there
            // ((day 30, day 60] excludes it) — the labels that move are the earlier ones.
            if entity == 1 && (10 * DAY..30 * DAY).contains(&anchor) {
                assert_eq!(tt.y[i], 0.0, "row {i} label before the append");
                assert_eq!(tt2.y[i], 1.0, "row {i} label after the append");
            } else {
                assert_eq!(tt2.y[i], tt.y[i], "label of row {i} moved");
            }
        }
    }

    #[test]
    fn anchors_at_the_edges() {
        let p = plan();
        // History shorter than the horizon: cutoff (50d - 10d) is fine, but first above it
        // gives none.
        assert!(anchors(&p, 4 * DAY).is_empty(), "cutoff is -6d");
        // Cutoff (20d - 10d horizon) is 10d: day 14 is past it, so the list stops at 7d.
        let p7 = AnchorPlan {
            spacing: 7 * DAY,
            ..plan()
        };
        assert_eq!(anchors(&p7, 20 * DAY), vec![0, 7 * DAY]);
        // Cutoff 14d (last 24d) lands exactly on a spacing multiple and is included.
        assert_eq!(anchors(&p7, 24 * DAY), vec![0, 7 * DAY, 14 * DAY]);
        // first above the cutoff: no anchors.
        let late_first = AnchorPlan {
            first: 100 * DAY,
            ..plan()
        };
        assert!(anchors(&late_first, 50 * DAY).is_empty());
        // A degenerate spacing yields no anchors rather than an infinite loop.
        let zero = AnchorPlan {
            spacing: 0,
            ..plan()
        };
        assert!(anchors(&zero, 50 * DAY).is_empty());
    }

    #[test]
    fn stages_split_in_order_and_refuse_bad_fractions() {
        let p = AnchorPlan {
            train_fraction: 0.8,
            valid_fraction: 0.1,
            ..plan()
        };
        let times: Vec<i64> = (0..10).map(|d| d * DAY).collect();
        let s = p.stages(&times).expect("valid fractions");
        assert_eq!(
            s,
            vec![
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Train,
                SplitStage::Valid,
                SplitStage::Test,
            ]
        );
        // Fractions summing above 1 are an error.
        let bad = AnchorPlan {
            train_fraction: 0.9,
            valid_fraction: 0.2,
            ..plan()
        };
        assert!(matches!(
            bad.stages(&times),
            Err(QueryError::BadAnchorPlan { .. })
        ));
        // So are NaN and out-of-range fractions.
        let nan = AnchorPlan {
            train_fraction: f64::NAN,
            valid_fraction: 0.1,
            ..plan()
        };
        assert!(matches!(
            nan.stages(&times),
            Err(QueryError::BadAnchorPlan { .. })
        ));
        let neg = AnchorPlan {
            train_fraction: -0.1,
            valid_fraction: 0.1,
            ..plan()
        };
        assert!(matches!(
            neg.stages(&times),
            Err(QueryError::BadAnchorPlan { .. })
        ));
        // Summing to exactly 1 leaves no test span, and is accepted.
        let exact = AnchorPlan {
            train_fraction: 0.8,
            valid_fraction: 0.2,
            ..plan()
        };
        assert_eq!(
            exact
                .stages(&times)
                .expect("sums to 1")
                .iter()
                .filter(|s| **s == SplitStage::Test)
                .count(),
            0
        );
        // An empty anchor list needs no stages.
        assert_eq!(p.stages(&[]).expect("empty"), Vec::new());
    }

    #[test]
    fn degenerate_plans_are_refused() {
        let schema = shop();
        let q = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id",
            &schema,
        )
        .expect("query parses");
        let tables = shop_tables();
        let zero_spacing = AnchorPlan {
            spacing: 0,
            ..plan()
        };
        assert!(matches!(
            training_table(&schema, &tables, &q, &zero_spacing),
            Err(QueryError::BadAnchorPlan { .. })
        ));
        let neg_horizon = AnchorPlan {
            horizon: -1,
            ..plan()
        };
        assert!(matches!(
            training_table(&schema, &tables, &q, &neg_horizon),
            Err(QueryError::BadAnchorPlan { .. })
        ));
    }

    #[test]
    fn inconsistent_table_data_is_refused() {
        let schema = shop();
        let q = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id",
            &schema,
        )
        .expect("query parses");

        // A time-less orders table cannot answer a temporal query.
        let mut untimed = shop_tables();
        untimed.tables[1].times = None;
        assert!(matches!(
            training_table(&schema, &untimed, &q, &plan()),
            Err(QueryError::MissingTimeColumn { .. })
        ));

        // Row counts that disagree with the keys.
        let mut ragged = shop_tables();
        ragged.tables[0].columns[0].push(9.9);
        assert!(matches!(
            training_table(&schema, &ragged, &q, &plan()),
            Err(QueryError::BadTableData { .. })
        ));

        // Missing foreign keys for the edge.
        let mut keyless = shop_tables();
        keyless.tables[1].fkeys.clear();
        assert!(matches!(
            training_table(&schema, &keyless, &q, &plan()),
            Err(QueryError::BadTableData { .. })
        ));
    }

    #[test]
    fn anchor_day_zero_counts_as_input_not_label() {
        // Entity 1's order sits exactly at anchor day 10. The filter (a-30d, a] counts it
        // (covered by the main test); here: the label (a, a+30d] must NOT.
        let (_q, tt) = filtered_query();
        let i = tt
            .entities
            .iter()
            .position(|&e| e == 1)
            .expect("entity 1 has rows");
        assert_eq!(tt.anchors[i], 10 * DAY);
        assert_eq!(tt.y[i], 0.0, "the at-anchor order is input, never label");
    }

    #[test]
    fn all_history_filter_window_reaches_the_oldest_rows() {
        let schema = shop();
        // Entity 1 gains an order 100 days before the epoch: only an all-history window sees
        // it, so with -INF entity 1 passes the filter already at anchor day 0.
        let mut tables = shop_tables();
        tables.tables[1]
            .times
            .as_mut()
            .expect("orders has times")
            .insert(0, -100 * DAY);
        tables.tables[1].keys.insert(0, 99);
        tables.tables[1].columns[0].insert(0, 1.0);
        tables.tables[1]
            .fkeys
            .get_mut(&0)
            .expect("edge 0 fkeys")
            .insert(0, 1);

        let q = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id \
             where count(orders.*, -inf, 0, days) > 0",
            &schema,
        )
        .expect("the -INF query must parse");
        let tt = training_table(&schema, &tables, &q, &plan()).expect("build");

        let i = (0..tt.n_rows())
            .find(|&i| tt.entities[i] == 1 && tt.anchors[i] == 0)
            .expect("entity 1 must pass the all-history filter at anchor day 0");
        assert_eq!(
            tt.columns[1][i], 1.0,
            "count_all sees exactly the old order"
        );
        assert_eq!(
            tt.y[i], 1.0,
            "the day-10 order is inside the (day 0, day 30] label window"
        );

        // The same query bounded to -30 days admits entity 1 only from anchor day 10 on
        // (the main test's filter): the all-history window is the difference.
        let q30 = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id \
             where count(orders.*, -30, 0, days) > 0",
            &schema,
        )
        .expect("the bounded query must parse");
        let tt30 = training_table(&schema, &tables, &q30, &plan()).expect("build");
        assert!(
            !tt30
                .entities
                .iter()
                .zip(&tt30.anchors)
                .any(|(&e, &a)| e == 1 && a == 0),
            "the bounded filter refuses entity 1 at anchor day 0"
        );
    }

    // ─── Oracle parity ──────────────────────────────────────────────────────────────

    /// xorshift64*, seeded deterministically; no dependency (the same generator
    /// `apeiron::map::hashtrinity::link`'s own tests use).
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A seeded pseudo-random shop: 6 customers (one own numeric column), two child tables
    /// (orders, clicks) with random parents, times at day resolution over a 120-day span —
    /// so seed 0x5EED draws two same-parent time ties into `orders`, and rows outside every
    /// window still occur — and random amounts.
    fn random_tables(seed: u64) -> (Schema, Tables) {
        let mut rng = Rng::new(seed);
        let schema = Schema {
            tables: vec![
                TableDef {
                    name: "customers".to_string(),
                    primary_key: "customer_id".to_string(),
                    time_column: Some("signup_at".to_string()),
                    columns: vec![ColumnDef {
                        name: "age".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
                TableDef {
                    name: "orders".to_string(),
                    primary_key: "order_id".to_string(),
                    time_column: Some("ordered_at".to_string()),
                    columns: vec![ColumnDef {
                        name: "amount".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
                TableDef {
                    name: "clicks".to_string(),
                    primary_key: "click_id".to_string(),
                    time_column: Some("at".to_string()),
                    columns: vec![ColumnDef {
                        name: "ms".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
            ],
            edges: vec![
                EdgeDef {
                    src_table: "orders".to_string(),
                    fkey: "customer_id".to_string(),
                    dst_table: "customers".to_string(),
                },
                EdgeDef {
                    src_table: "clicks".to_string(),
                    fkey: "customer_id".to_string(),
                    dst_table: "customers".to_string(),
                },
            ],
        };
        let mut customers = TableData {
            times: Some(Vec::new()),
            keys: Vec::new(),
            columns: vec![Vec::new()],
            fkeys: HashMap::new(),
        };
        for i in 0..6 {
            customers
                .times
                .as_mut()
                .expect("some")
                .push(i as i64 * DAY - 6 * DAY);
            customers.keys.push(i as u32);
            customers.columns[0].push(20.0 + rng.below(50) as f64);
        }
        let mut child = |edge: usize, n_rows: usize| {
            let mut td = TableData {
                times: Some(Vec::new()),
                keys: Vec::new(),
                columns: vec![Vec::new()],
                fkeys: HashMap::new(),
            };
            for r in 0..n_rows {
                td.times
                    .as_mut()
                    .expect("some")
                    .push((rng.below(120) as i64 - 100) * DAY);
                td.keys.push(1000 + r as u32);
                td.columns[0].push(rng.below(1000) as f64 / 10.0);
                td.fkeys.entry(edge).or_default().push(rng.below(6) as u32);
            }
            td
        };
        let orders = child(0, 40);
        let clicks = child(1, 25);
        (
            schema,
            Tables {
                tables: vec![customers, orders, clicks],
            },
        )
    }

    /// The oracle builder: `training_table`'s output with every window evaluated by a plain
    /// scan of the entity's child rows instead of the link store. The resolution checks are
    /// skipped: queries and tables here come from this module.
    fn training_table_naive(
        schema: &Schema,
        tables: &Tables,
        query: &PredictiveQuery,
        plan: &AnchorPlan,
    ) -> TrainingTable {
        let entity_name = query.entity_table.as_str();
        let eti = schema
            .table_index(entity_name)
            .expect("entity table in schema");
        let etd = &tables.tables[eti];

        // The needed edges: every edge into the entity table, in schema order (identical to
        // the builder's order).
        let needed: Vec<(usize, usize)> = schema
            .edges
            .iter()
            .enumerate()
            .filter(|&(_, e)| e.dst_table == entity_name)
            .map(|(ei, e)| (ei, schema.table_index(&e.src_table).expect("child table")))
            .collect();

        // Resolve target and filter to (child table, needed slot, data column).
        let resolve = |cond: &Condition| -> (usize, usize, Option<usize>) {
            let (tname, col) = split_fqn(cond.agg.column_fqn()).expect("table.column");
            let ti = schema.table_index(tname).expect("table in schema");
            let ei = schema
                .edge_index(tname, entity_name)
                .expect("edge to the entity");
            let slot = needed
                .iter()
                .position(|&(e, _)| e == ei)
                .expect("edge in needed");
            let dc = if col == "*" {
                assert!(!cond.agg.reads_column(), "table.* is COUNT only");
                None
            } else {
                Some(schema.numeric_data_pos(ti, col).expect("numeric column"))
            };
            (ti, slot, dc)
        };
        let t_cond = query.target.condition();
        let (t_ti, t_slot, t_dc) = resolve(t_cond);
        let f_res = query.entity_filter.as_ref().map(|c| (resolve(c), c));

        // Anchors and stages, identically to the builder.
        let last_time = tables
            .tables
            .iter()
            .filter_map(|td| td.times.as_ref())
            .flatten()
            .copied()
            .max()
            .expect("some table has times");
        let anchor_times = anchors(plan, last_time);
        let stages = plan.stages(&anchor_times).expect("valid fractions");

        // The feature sources, in the builder's order.
        enum Src {
            Own(usize),
            Edge {
                slot: usize,
                dc: usize,
                back: Option<i64>,
                agg: WinAgg,
            },
        }
        let mut srcs: Vec<Src> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        for (pos, &col) in schema.numeric_columns(eti).iter().enumerate() {
            names.push(format!(
                "{entity_name}.{}",
                schema.tables[eti].columns[col].name
            ));
            srcs.push(Src::Own(pos));
        }
        for (slot, &(_, cti)) in needed.iter().enumerate() {
            let cname = &schema.tables[cti].name;
            let ncols: Vec<&str> = schema
                .numeric_columns(cti)
                .iter()
                .map(|&c| schema.tables[cti].columns[c].name.as_str())
                .collect();
            for (wname, back) in BACKWARD_WINDOWS {
                for (dc, colname) in ncols.iter().enumerate() {
                    for agg in WinAgg::ALL {
                        names.push(format!("{cname}.{colname}_{}_{}", agg.name(), wname));
                        srcs.push(Src::Edge {
                            slot,
                            dc,
                            back,
                            agg,
                        });
                    }
                }
            }
        }

        let mut out = TrainingTable {
            columns: vec![Vec::new(); srcs.len()],
            feature_names: names,
            ..TrainingTable::default()
        };

        // Candidate child rows per entity per edge, by scan — the oracle's cut. The rows are
        // ordered time-ascending with ties child-ascending, the link fold's own order, so the
        // f64 sums are bit-identical.
        let oracle_cands = |key: u32| -> Vec<Vec<usize>> {
            needed
                .iter()
                .map(|&(ei, cti)| {
                    let td = &tables.tables[cti];
                    let fks = &td.fkeys[&ei];
                    let times = td.times.as_deref().expect("times");
                    let mut rows: Vec<usize> =
                        (0..td.keys.len()).filter(|&r| fks[r] == key).collect();
                    rows.sort_by_key(|&r| (times[r], r));
                    rows
                })
                .collect()
        };

        for (ent_row, &key) in etd.keys.iter().enumerate() {
            let cands = oracle_cands(key);
            for (ai, &a) in anchor_times.iter().enumerate() {
                if let Some(((ti, slot, dc), cond)) = &f_res {
                    let times = tables.tables[*ti].times.as_deref().expect("times");
                    let values = dc.map(|d| tables.tables[*ti].columns[d].as_slice());
                    let v = eval_condition_naive(&cands[*slot], times, values, cond, a);
                    if !cond.op.eval(v.of(&cond.agg), cond.constant) {
                        continue;
                    }
                }

                let times = tables.tables[t_ti].times.as_deref().expect("times");
                let values = t_dc.map(|d| tables.tables[t_ti].columns[d].as_slice());
                let tv = eval_condition_naive(&cands[t_slot], times, values, t_cond, a);
                let y = match &query.target {
                    Target::Numeric(_) => tv.of(&t_cond.agg),
                    Target::Binary(c) => {
                        if c.op.eval(tv.of(&c.agg), c.constant) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };

                for (fi, s) in srcs.iter().enumerate() {
                    let v = match s {
                        Src::Own(pos) => etd.columns[*pos][ent_row],
                        Src::Edge {
                            slot,
                            dc,
                            back,
                            agg,
                        } => {
                            let (_, cti) = needed[*slot];
                            let td = &tables.tables[cti];
                            let times = td.times.as_deref().expect("times");
                            let values = td.columns[*dc].as_slice();
                            let lo = back.map(|s| i128::from(a) - i128::from(s));
                            agg.pick(aggregate_naive(
                                &cands[*slot],
                                times,
                                Some(values),
                                lo,
                                i128::from(a),
                            ))
                        }
                    };
                    out.columns[fi].push(v);
                }

                out.y.push(y);
                out.stage.push(stages[ai]);
                out.entities.push(key);
                out.anchors.push(a);
            }
        }
        out
    }

    #[test]
    fn link_store_matches_the_naive_oracle() {
        let (schema, tables) = random_tables(0x5EED);
        // The test exists for the tie: one parent with two child rows at the same time, so
        // the equal-time order of the link fold is checked against the oracle's. Fail here
        // rather than silently drop the coverage if the draw changes again.
        assert!(
            tables.tables[1..].iter().any(|td| {
                let times = td.times.as_deref().expect("times");
                td.fkeys.values().any(|fks| {
                    (0..td.keys.len()).any(|a| {
                        (a + 1..td.keys.len()).any(|b| times[a] == times[b] && fks[a] == fks[b])
                    })
                })
            }),
            "the random data lost its same-parent time tie; parity no longer exercises it",
        );
        let plan = AnchorPlan {
            horizon: 10 * DAY,
            spacing: 5 * DAY,
            first: -200 * DAY,
            train_fraction: 0.5,
            valid_fraction: 0.25,
        };
        for text in [
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id \
             where count(orders.*, -inf, 0) > 0",
            "predict sum(orders.amount, 0, 90, hours) >= 5.5 for each customers.customer_id \
             where sum(clicks.ms, -168, 0, hours) > 1.0",
        ] {
            let q = parse(text, &schema).expect("the random query must parse");
            let got = training_table(&schema, &tables, &q, &plan)
                .expect("the link-store build must succeed");
            let want = training_table_naive(&schema, &tables, &q, &plan);
            assert_eq!(
                got.feature_names, want.feature_names,
                "names differ: {text}"
            );
            assert_eq!(got.columns, want.columns, "feature columns differ: {text}");
            assert_eq!(got.y, want.y, "labels differ: {text}");
            assert_eq!(got.stage, want.stage, "stages differ: {text}");
            assert_eq!(got.entities, want.entities, "entities differ: {text}");
            assert_eq!(got.anchors, want.anchors, "anchors differ: {text}");
        }
    }

    // ─── Feature families ───────────────────────────────────────────────────────────

    /// users <- posts <- votes, plus notes (a child table with no numeric columns): the
    /// two-hop chain the path family needs, votes reaching the entity through posts.
    fn chain() -> Schema {
        Schema {
            tables: vec![
                TableDef {
                    name: "users".to_string(),
                    primary_key: "user_id".to_string(),
                    time_column: Some("joined_at".to_string()),
                    columns: vec![ColumnDef {
                        name: "karma".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
                TableDef {
                    name: "posts".to_string(),
                    primary_key: "post_id".to_string(),
                    time_column: Some("posted_at".to_string()),
                    columns: vec![ColumnDef {
                        name: "score".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
                TableDef {
                    name: "notes".to_string(),
                    primary_key: "note_id".to_string(),
                    time_column: Some("at".to_string()),
                    columns: vec![],
                },
                TableDef {
                    name: "votes".to_string(),
                    primary_key: "vote_id".to_string(),
                    time_column: Some("at".to_string()),
                    columns: vec![ColumnDef {
                        name: "weight".to_string(),
                        kind: ColumnKind::Numeric,
                    }],
                },
            ],
            edges: vec![
                EdgeDef {
                    src_table: "posts".to_string(),
                    fkey: "user_id".to_string(),
                    dst_table: "users".to_string(),
                },
                EdgeDef {
                    src_table: "notes".to_string(),
                    fkey: "user_id".to_string(),
                    dst_table: "users".to_string(),
                },
                EdgeDef {
                    src_table: "votes".to_string(),
                    fkey: "post_id".to_string(),
                    dst_table: "posts".to_string(),
                },
            ],
        }
    }

    /// users u0 (joined day 0, karma 5), u1 (day 0, 7), u2 (day 10, 9). posts p0 (u0, day
    /// 1, score 5), p1 (u0, day 3, 7), p2 (u1, day 2, 9), p3 (u0, day 11 — after every
    /// interesting anchor). notes n0 (u0, day 2), n1 (u2, day 12). votes v0 (p0, day 2,
    /// weight 1), v1 (p0, day 5, 2), v2 (p1, day 10 exactly, 4), v3 (p1, one second past
    /// day 10, 8), v4 (p3, day 9 — its parent post is hidden at day 10, 16).
    fn chain_tables() -> Tables {
        let mut posts_fkeys = HashMap::new();
        posts_fkeys.insert(0usize, vec![0u32, 0, 1, 0]);
        let mut notes_fkeys = HashMap::new();
        notes_fkeys.insert(1usize, vec![0u32, 2]);
        let mut votes_fkeys = HashMap::new();
        votes_fkeys.insert(2usize, vec![10u32, 10, 11, 11, 13]);
        Tables {
            tables: vec![
                TableData {
                    times: Some(vec![0, 0, 10 * DAY]),
                    keys: vec![0, 1, 2],
                    columns: vec![vec![5.0, 7.0, 9.0]],
                    fkeys: HashMap::new(),
                },
                TableData {
                    times: Some(vec![DAY, 3 * DAY, 2 * DAY, 11 * DAY]),
                    keys: vec![10, 11, 12, 13],
                    columns: vec![vec![5.0, 7.0, 9.0, 1.0]],
                    fkeys: posts_fkeys,
                },
                TableData {
                    times: Some(vec![2 * DAY, 12 * DAY]),
                    keys: vec![20, 21],
                    columns: vec![],
                    fkeys: notes_fkeys,
                },
                TableData {
                    times: Some(vec![2 * DAY, 5 * DAY, 10 * DAY, 10 * DAY + 1, 9 * DAY]),
                    keys: vec![30, 31, 32, 33, 34],
                    columns: vec![vec![1.0, 2.0, 4.0, 8.0, 16.0]],
                    fkeys: votes_fkeys,
                },
            ],
        }
    }

    fn chain_plan() -> AnchorPlan {
        AnchorPlan {
            horizon: 0,
            spacing: 5 * DAY,
            first: 0,
            train_fraction: 0.5,
            valid_fraction: 0.25,
        }
    }

    fn chain_query(schema: &Schema) -> PredictiveQuery {
        parse(
            "predict count(posts.*, 0, 30) > 0 for each users.user_id",
            schema,
        )
        .expect("the chain query must parse")
    }

    fn all_families() -> FeatureSet {
        FeatureSet {
            child_rows: true,
            age: true,
            recency: true,
            path: true,
            ..FeatureSet::default()
        }
    }

    #[test]
    fn added_families_emit_in_order_and_default_matches_the_old_output() {
        let schema = chain();
        let tables = chain_tables();
        let q = chain_query(&schema);
        let tt = training_table_with(&schema, &tables, &q, &chain_plan(), &all_families())
            .expect("the all-families build must succeed");

        assert_eq!(tt.feature_names.len(), 58);
        assert_eq!(tt.feature_names[0], "users.karma");
        assert_eq!(tt.feature_names[1], "posts.score_count_all");
        assert_eq!(tt.feature_names[21], "posts.rows_count_all");
        assert_eq!(tt.feature_names[24], "posts.rows_count_7d");
        assert_eq!(tt.feature_names[25], "notes.rows_count_all");
        assert_eq!(tt.feature_names[29], "users_age_days");
        assert_eq!(tt.feature_names[30], "posts.since_last_days");
        assert_eq!(tt.feature_names[31], "posts.since_first_days");
        assert_eq!(tt.feature_names[32], "notes.since_last_days");
        assert_eq!(tt.feature_names[33], "notes.since_first_days");
        assert_eq!(tt.feature_names[34], "votes.via_posts.rows_count_all");
        assert_eq!(tt.feature_names[35], "votes.via_posts.weight_count_all");
        assert_eq!(tt.feature_names[36], "votes.via_posts.weight_sum_all");
        assert_eq!(tt.feature_names[37], "votes.via_posts.weight_avg_all");
        assert_eq!(tt.feature_names[54], "votes.via_posts.weight_sum_7d");
        assert_eq!(tt.feature_names[55], "votes.via_posts.weight_avg_7d");
        assert_eq!(tt.feature_names[57], "votes.via_posts.weight_max_7d");

        // The default set reproduces the pre-change output exactly: the same leading
        // columns and nothing else.
        let plain = training_table(&schema, &tables, &q, &chain_plan())
            .expect("the default build must succeed");
        assert_eq!(plain.feature_names, tt.feature_names[..21]);
        assert_eq!(plain.columns, tt.columns[..21]);
    }

    #[test]
    fn added_families_match_naive_scans() {
        let schema = chain();
        let tables = chain_tables();
        let q = chain_query(&schema);
        let tt = training_table_with(&schema, &tables, &q, &chain_plan(), &all_families())
            .expect("the all-families build must succeed");

        let users = &tables.tables[0];
        let posts = &tables.tables[1];
        let notes = &tables.tables[2];
        let votes = &tables.tables[3];
        let u_times = users.times.as_deref().expect("users times");
        let p_times = posts.times.as_deref().expect("posts times");
        let n_times = notes.times.as_deref().expect("notes times");
        let v_times = votes.times.as_deref().expect("votes times");
        let p_fks = &posts.fkeys[&0];
        let n_fks = &notes.fkeys[&1];
        let v_fks = &votes.fkeys[&2];

        for i in 0..tt.n_rows() {
            let key = tt.entities[i];
            let a = tt.anchors[i];
            let mut want = Vec::with_capacity(tt.feature_names.len());

            // entity
            want.push(users.columns[0][key as usize]);

            // child: posts, five aggregates per window, folded in the link fold's order
            // (time-ascending, ties row-ascending) so the f64 sums are bit-identical.
            let mut p_rows: Vec<usize> =
                (0..posts.keys.len()).filter(|&r| p_fks[r] == key).collect();
            p_rows.sort_by_key(|&r| (p_times[r], r));
            for (_, back) in BACKWARD_WINDOWS {
                let lo = back.map(|s| i128::from(a) - i128::from(s));
                let v = aggregate_naive(
                    &p_rows,
                    p_times,
                    Some(posts.columns[0].as_slice()),
                    lo,
                    i128::from(a),
                );
                for agg in WinAgg::ALL {
                    want.push(agg.pick(v));
                }
            }

            // child_rows: posts then notes
            for (fks, times) in [(p_fks.as_slice(), p_times), (n_fks.as_slice(), n_times)] {
                for (_, back) in BACKWARD_WINDOWS {
                    let n = (0..times.len())
                        .filter(|&r| {
                            fks[r] == key
                                && times[r] <= a
                                && back.is_none_or(|s| times[r] > a - s)
                        })
                        .count();
                    want.push(n as f64);
                }
            }

            // age
            want.push((a - u_times[key as usize]) as f64 / 86_400.0);

            // recency: posts then notes, latest then earliest
            for (fks, times) in [(p_fks.as_slice(), p_times), (n_fks.as_slice(), n_times)] {
                let vis: Vec<i64> = (0..times.len())
                    .filter(|&r| fks[r] == key && times[r] <= a)
                    .map(|r| times[r])
                    .collect();
                want.push(if vis.is_empty() {
                    -1.0
                } else {
                    (a - vis.iter().copied().max().expect("some row")) as f64 / 86_400.0
                });
                want.push(if vis.is_empty() {
                    -1.0
                } else {
                    (a - vis.iter().copied().min().expect("some row")) as f64 / 86_400.0
                });
            }

            // path: votes.via_posts, one scan in votes row order like the builder's
            for (_, back) in BACKWARD_WINDOWS {
                let mut cnt = 0.0;
                let mut sum = 0.0;
                let mut min = 0.0;
                let mut max = 0.0;
                for r in 0..votes.keys.len() {
                    let t = v_times[r];
                    if t > a {
                        continue;
                    }
                    if let Some(s) = back {
                        if t <= a - s {
                            continue;
                        }
                    }
                    let pp = posts
                        .keys
                        .iter()
                        .position(|&k| k == v_fks[r])
                        .expect("the vote's post exists");
                    if p_times[pp] > a {
                        continue; // the child post is hidden at this anchor
                    }
                    if p_fks[pp] != key {
                        continue; // the post belongs to another entity
                    }
                    let x = votes.columns[0][r];
                    if cnt == 0.0 {
                        min = x;
                        max = x;
                    } else {
                        min = min.min(x);
                        max = max.max(x);
                    }
                    cnt += 1.0;
                    sum += x;
                }
                want.push(cnt);
                want.push(cnt); // the column count equals the row count (no nulls here)
                want.push(sum);
                want.push(if cnt > 0.0 { sum / cnt } else { 0.0 });
                want.push(min);
                want.push(max);
            }

            assert_eq!(row_at(&tt, i), want, "row {i} (entity {key}, anchor {a})");
        }
    }

    #[test]
    fn path_recency_and_age_respect_the_anchor() {
        let schema = chain();
        let tables = chain_tables();
        let q = chain_query(&schema);
        let tt = training_table_with(&schema, &tables, &q, &chain_plan(), &all_families())
            .expect("the all-families build must succeed");

        // Row order: entity-major, anchors 0, 5d, 10d; u0 rows 0..3, u1 3..6, u2 6..9.
        assert_eq!(tt.n_rows(), 9);
        assert_eq!(tt.entities, vec![0, 0, 0, 1, 1, 1, 2, 2, 2]);

        // u0 at anchor day 10 (row 2): p3 (day 11) is out of every window; the day-10
        // vote v2 is exactly at the anchor and counts, the one-second-later v3 does not,
        // and v4's parent post p3 is after the anchor, so v4 counts for nobody. The 7-day
        // window (day 3, day 10] holds p1 not p0, so its row count is 0 and v0 drops out.
        let r = row_at(&tt, 2);
        assert_eq!(r[29], 10.0, "u0's age at day 10");
        assert_eq!(
            &r[21..25],
            &[2.0, 2.0, 2.0, 0.0],
            "u0's posts row counts, window by window"
        );
        assert_eq!(
            &r[30..32],
            &[7.0, 9.0],
            "u0's posts recency: p1 (day 3) then p0 (day 1)"
        );
        assert_eq!(&r[32..34], &[8.0, 8.0], "u0's notes recency: n0 only");
        assert_eq!(
            &r[34..40],
            &[3.0, 3.0, 7.0, 7.0 / 3.0, 1.0, 4.0],
            "u0's votes.via_posts all-history window: v0, v1, v2"
        );
        assert_eq!(
            &r[52..58],
            &[2.0, 2.0, 6.0, 3.0, 2.0, 4.0],
            "u0's votes.via_posts 7-day window: v1, v2"
        );

        // u0 at anchor day 0 (row 0): nothing visible yet — zero counts, recency -1.
        let r0 = row_at(&tt, 0);
        assert_eq!(r0[29], 0.0, "u0's age at day 0");
        assert_eq!(&r0[21..29], &[0.0; 8], "no child rows in any window at day 0");
        assert_eq!(&r0[30..34], &[-1.0; 4], "no child rows, recency -1");
        assert_eq!(&r0[34..58], &[0.0; 24], "no grandchild rows");

        // u1 at day 10 (row 5): no votes through p2, and v3 (one second past the anchor)
        // sits on p1, which belongs to u0.
        let r5 = row_at(&tt, 5);
        assert_eq!(&r5[21..25], &[1.0, 1.0, 1.0, 0.0], "u1's posts row counts");
        assert_eq!(&r5[34..58], &[0.0; 24], "u1 has no votes through p2");

        // u2 at day 10 (row 8): joined day 10 so age 0; n1 (day 12) is after the anchor;
        // no posts, no votes.
        let r8 = row_at(&tt, 8);
        assert_eq!(r8[29], 0.0, "u2 joined day 10: age 0 at day 10");
        assert_eq!(&r8[21..29], &[0.0; 8]);
        assert_eq!(&r8[30..34], &[-1.0; 4], "n1 (day 12) is after the anchor");
        assert_eq!(&r8[34..58], &[0.0; 24]);
    }

    #[test]
    fn switched_on_families_reject_the_untimed_tables_they_need() {
        let schema = chain();
        let q = chain_query(&schema);

        // notes untimed: child_rows and recency read its times, the default families do
        // not.
        let mut tables = chain_tables();
        tables.tables[2].times = None;
        let err = training_table_with(
            &schema,
            &tables,
            &q,
            &chain_plan(),
            &FeatureSet {
                child_rows: true,
                ..FeatureSet::default()
            },
        )
        .expect_err("child_rows needs notes' times");
        assert!(matches!(err, QueryError::MissingTimeColumn { .. }));
        let err = training_table_with(
            &schema,
            &tables,
            &q,
            &chain_plan(),
            &FeatureSet {
                recency: true,
                ..FeatureSet::default()
            },
        )
        .expect_err("recency needs notes' times");
        assert!(matches!(err, QueryError::MissingTimeColumn { .. }));
        training_table_with(&schema, &tables, &q, &chain_plan(), &FeatureSet::default())
            .expect_err("the child family needs notes' times, unchanged from before");

        // votes untimed: the path family reads its times.
        let mut tables = chain_tables();
        tables.tables[3].times = None;
        let err = training_table_with(
            &schema,
            &tables,
            &q,
            &chain_plan(),
            &FeatureSet {
                path: true,
                ..FeatureSet::default()
            },
        )
        .expect_err("path needs votes' times");
        assert!(matches!(err, QueryError::MissingTimeColumn { .. }));

        // users untimed: the age family reads the entity table's times.
        let mut tables = chain_tables();
        tables.tables[0].times = None;
        let err = training_table_with(
            &schema,
            &tables,
            &q,
            &chain_plan(),
            &FeatureSet {
                age: true,
                ..FeatureSet::default()
            },
        )
        .expect_err("age needs users' times");
        assert!(matches!(err, QueryError::MissingTimeColumn { .. }));
    }

    /// The binning contract `examples/h2h_arm` runs on: binning straight into the train
    /// and valid vectors equals the plain two-step path — edges fit on the train rows,
    /// every row binned with them, train and valid sliced out — and the raw column is
    /// released once its bins exist.
    #[test]
    fn binned_train_valid_matches_the_two_step_path() {
        let (_q, mut tt) = filtered_query();
        let n_bins = 4;
        let train_idx: Vec<usize> = (0..tt.n_rows())
            .filter(|&i| tt.stage[i] == SplitStage::Train)
            .collect();
        let valid_idx: Vec<usize> = (0..tt.n_rows())
            .filter(|&i| tt.stage[i] == SplitStage::Valid)
            .collect();

        // The plain two-step path, on columns that keep their raw values.
        let mut plain_edges = Vec::with_capacity(tt.columns.len());
        let mut full_bins = Vec::with_capacity(tt.columns.len());
        for col in &tt.columns {
            let train_col: Vec<f64> = train_idx.iter().map(|&i| col[i]).collect();
            let e = crate::fit_quantile_edges(&train_col, n_bins);
            full_bins.push(crate::apply_quantile_edges(col, &e));
            plain_edges.push(e);
        }
        let slice = |idx: &[usize]| -> Vec<Vec<u32>> {
            full_bins
                .iter()
                .map(|c| idx.iter().map(|&i| c[i]).collect())
                .collect()
        };

        let (edges, train_bins, valid_bins) =
            binned_train_valid(&mut tt.columns, &train_idx, &valid_idx, n_bins);
        assert_eq!(edges, plain_edges);
        assert_eq!(train_bins, slice(&train_idx));
        assert_eq!(valid_bins, slice(&valid_idx));
        assert_eq!(train_bins[0].len(), train_idx.len());
        assert_eq!(valid_bins[0].len(), valid_idx.len());
        assert_eq!(train_bins.len(), tt.feature_names.len());
        // Every raw column was released as soon as its bins existed.
        assert!(tt.columns.iter().all(Vec::is_empty));
    }
}
