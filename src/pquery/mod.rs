//! The predictive-query slice — boost's answer to kumo-engine's PQL: parse one sentence
//! against a [`Schema`](query::Schema) and materialise the labelled training rows it denotes
//! at many past anchor times.
//!
//! * [`query`] — the [`Schema`](query::Schema), the parsed
//!   [`PredictiveQuery`](query::PredictiveQuery), and [`parse`](query::parse) with its
//!   position-carrying [`QueryError`](query::QueryError).
//! * [`table`] — the [`AnchorPlan`](table::AnchorPlan), [`anchors`](table::anchors), the
//!   [`SplitStage`](table::SplitStage) split, and
//!   [`training_table`](table::training_table) with the point-in-time windows of the slice.
//!
//! The window scan in `table` stays (compiled for the tests) as the oracle the parity test
//! checks the link-store path against; windows are cut through one
//! `apeiron::map::hashtrinity::Links` per edge into the entity table.

pub mod query;
pub mod table;

pub use query::{
    ALL_HISTORY, Agg, CmpOp, ColumnDef, ColumnKind, Condition, EdgeDef, PredictiveQuery,
    QueryError, Schema, TableDef, Target, TimeUnit, Window, parse, split_fqn,
};
pub use table::{
    AnchorPlan, SplitStage, TableData, Tables, TrainingTable, anchors, training_table,
};
