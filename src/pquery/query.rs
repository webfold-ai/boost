//! The predictive query: one sentence, parsed against a [`Schema`] into a typed
//! [`PredictiveQuery`].
//!
//! The accepted subset is kumo-engine's PQL (`packages/kumo-pql/kumopql/grammar/PQLGrammar.g4`
//! in the research clone) narrowed to the temporal core this crate needs:
//!
//! ```text
//! PREDICT <agg>(<table>.<column>, <start>|-INF, <end>[, <unit>]) [<op> <number>]
//!   FOR EACH <table>.<column> [WHERE <agg>(<table>.<column>, <start>|-INF, <end>[, <unit>]) <op> <number>]
//! ```
//!
//! with `COUNT(table.*)` and `COUNT(table.column)`, `SUM|AVG|MIN|MAX(table.column)`, keywords
//! case-insensitive, arbitrary white space, and `days` as the default time unit (as in kumo,
//! the unit argument is optional). A query in `months` is refused
//! ([`QueryError::MonthsUnit`]): this slice's windows are fixed second counts and a calendar
//! month is not one. Comparison operators are the six arithmetic ones (`< <= > >= = !=`); the
//! constant after them is an integer or decimal literal.
//!
//! Time semantics follow kumo: a window `(start, end]` in `unit`s sits around the anchor time,
//! half-open on the left and closed on the right, and a start of `-INF`
//! ([`ALL_HISTORY`]) means all history. The target must look forward
//! (both bounds non-negative, start strictly below end); the entity filter must look back
//! (end at most 0). Together with the left-open right-closed shape this gives kumo's split:
//! an entry exactly at the anchor is input for the filter, never part of the label.
//!
//! Identifiers (table and column names) are case-sensitive and ASCII
//! (`[_a-zA-Z][_a-zA-Z0-9]*`), exactly kumo's `ID` terminal; only keywords fold case.

use std::fmt;

/// A window start of `i64::MIN`: the aggregation runs over all history, with no lower bound
/// (kumo's `-INF` / `-INFINITY`).
pub const ALL_HISTORY: i64 = i64::MIN;

// ─── Schema ─────────────────────────────────────────────────────────────────────

/// The relational skeleton a query is parsed and materialised against: tables with a primary
/// key and optional time column, plus foreign-key edges (many source rows reference one
/// destination row).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    /// The tables, referenced by name.
    pub tables: Vec<TableDef>,
    /// Edges `src_table.fkey -> dst_table`: many source rows reference one destination row.
    pub edges: Vec<EdgeDef>,
}

/// One table definition.
#[derive(Clone, Debug, PartialEq)]
pub struct TableDef {
    /// The table's name, as used in a query.
    pub name: String,
    /// The primary key column's name — what `FOR EACH table.column` must name.
    pub primary_key: String,
    /// The time column's name, if the table is temporal. A query aggregation over a table
    /// without one cannot be evaluated and is refused at table build time.
    pub time_column: Option<String>,
    /// The columns, in schema order.
    pub columns: Vec<ColumnDef>,
}

/// One column definition.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnDef {
    /// The column's name, as used in a query.
    pub name: String,
    /// Numeric or categorical. Categorical columns are named by the schema but carry no data
    /// and are not features in this slice.
    pub kind: ColumnKind,
}

/// The kind of a column: numeric columns feed sums and features; categorical columns are
/// carried by the schema only in this slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnKind {
    /// A real-valued column: valid for `SUM`/`AVG`/`MIN`/`MAX` and usable as a feature.
    Numeric,
    /// A categorical column: named by the schema, not aggregated and not a feature here.
    Categorical,
}

/// A foreign-key edge: rows of `src_table` carry an `fkey` value pointing at one row of
/// `dst_table`.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeDef {
    /// The many-side table.
    pub src_table: String,
    /// The foreign key column on the source table (its dense `u32` values are the
    /// destination rows' keys).
    pub fkey: String,
    /// The one-side table.
    pub dst_table: String,
}

impl Schema {
    /// The index of the named table, if present.
    #[must_use]
    pub fn table_index(&self, name: &str) -> Option<usize> {
        self.tables.iter().position(|t| t.name == name)
    }

    /// The index of the named column within a table, if present.
    #[must_use]
    pub fn column_index(&self, table: usize, name: &str) -> Option<usize> {
        self.tables
            .get(table)?
            .columns
            .iter()
            .position(|c| c.name == name)
    }

    /// The index of the first edge from `src_table` to `dst_table`, if present.
    #[must_use]
    pub fn edge_index(&self, src_table: &str, dst_table: &str) -> Option<usize> {
        self.edges
            .iter()
            .position(|e| e.src_table == src_table && e.dst_table == dst_table)
    }

    /// The positions (within the table def's own `columns`) of the `Numeric` columns, in order.
    #[must_use]
    pub fn numeric_columns(&self, table: usize) -> Vec<usize> {
        let Some(def) = self.tables.get(table) else {
            return Vec::new();
        };
        def.columns
            .iter()
            .enumerate()
            .filter(|(_, c)| c.kind == ColumnKind::Numeric)
            .map(|(i, _)| i)
            .collect()
    }

    /// The position of a named column among the table's `Numeric` columns only — the index into
    /// the `columns` of the matching [`crate::pquery::table::TableData`]. `None` if the column
    /// is absent or not numeric.
    #[must_use]
    pub fn numeric_data_pos(&self, table: usize, column: &str) -> Option<usize> {
        let def = self.tables.get(table)?;
        let mut pos = 0usize;
        for c in &def.columns {
            if c.kind == ColumnKind::Numeric {
                if c.name == column {
                    return Some(pos);
                }
                pos += 1;
            }
        }
        None
    }
}

// ─── Query types ────────────────────────────────────────────────────────────────

/// A time unit. `months` has no variant on purpose: a calendar month is not a fixed second
/// count, and this slice's windows are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeUnit {
    /// 3600 seconds.
    Hours,
    /// 86_400 seconds.
    Days,
}

impl TimeUnit {
    /// The unit's length in seconds.
    #[must_use]
    pub fn seconds(self) -> i64 {
        match self {
            TimeUnit::Hours => 3_600,
            TimeUnit::Days => 86_400,
        }
    }

    /// The lowercase unit word.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            TimeUnit::Hours => "hours",
            TimeUnit::Days => "days",
        }
    }
}

/// A time window `(start, end]` counted in [`TimeUnit`]s around an anchor time. `start` of
/// [`ALL_HISTORY`] means all history (no lower bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// The lower bound in units (excluded from the window); [`ALL_HISTORY`] for all history.
    pub start: i64,
    /// The upper bound in units (included in the window).
    pub end: i64,
    /// The unit both bounds are counted in.
    pub unit: TimeUnit,
}

/// An aggregation over one table column inside a window. Every variant carries a fully
/// qualified `table.column` (`Count` included — it names the table being counted);
/// `table.*` is valid for [`Agg::Count`] only.
#[derive(Clone, Debug, PartialEq)]
pub enum Agg {
    /// Row count of the named table in the window (`table.*`, or a named column).
    Count(String),
    /// Sum of a numeric column over the window.
    Sum(String),
    /// Mean of a numeric column over the window (0 for an empty window).
    Avg(String),
    /// Minimum of a numeric column over the window (0 for an empty window).
    Min(String),
    /// Maximum of a numeric column over the window (0 for an empty window).
    Max(String),
}

impl Agg {
    /// The lowercase aggregation word.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Agg::Count(_) => "count",
            Agg::Sum(_) => "sum",
            Agg::Avg(_) => "avg",
            Agg::Min(_) => "min",
            Agg::Max(_) => "max",
        }
    }

    /// The fully qualified `table.column` (or `table.*`) the aggregation runs over.
    #[must_use]
    pub fn column_fqn(&self) -> &str {
        match self {
            Agg::Count(c) | Agg::Sum(c) | Agg::Avg(c) | Agg::Min(c) | Agg::Max(c) => c,
        }
    }

    /// Whether the aggregation reads its column's values (`false` only for [`Agg::Count`],
    /// which counts rows).
    #[must_use]
    pub fn reads_column(&self) -> bool {
        !matches!(self, Agg::Count(_))
    }
}

/// Split a fully qualified `table.column` (or `table.*`) into its two parts.
#[must_use]
pub fn split_fqn(fqn: &str) -> Option<(&str, &str)> {
    let (t, c) = fqn.split_once('.')?;
    if t.is_empty() || c.is_empty() {
        return None;
    }
    Some((t, c))
}

/// A comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `=`
    Eq,
    /// `!=`
    Ne,
}

impl CmpOp {
    /// Evaluate the comparison.
    #[must_use]
    pub fn eval(self, x: f64, constant: f64) -> bool {
        match self {
            CmpOp::Lt => x < constant,
            CmpOp::Le => x <= constant,
            CmpOp::Gt => x > constant,
            CmpOp::Ge => x >= constant,
            CmpOp::Eq => x == constant,
            CmpOp::Ne => x != constant,
        }
    }

    /// The operator's source spelling.
    #[must_use]
    pub fn symbol(self) -> &'static str {
        match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
            CmpOp::Eq => "=",
            CmpOp::Ne => "!=",
        }
    }
}

/// One `agg(window) op constant` test — the shape of a target condition and of an entity
/// filter condition.
#[derive(Clone, Debug, PartialEq)]
pub struct Condition {
    /// The aggregation.
    pub agg: Agg,
    /// The time window it runs over, around the anchor.
    pub window: Window,
    /// The comparison. Ignored by a [`Target::Numeric`] target (the parser stores
    /// [`CmpOp::Eq`] there).
    pub op: CmpOp,
    /// The comparison constant. Ignored by a [`Target::Numeric`] target (the parser stores 0).
    pub constant: f64,
}

/// What a query predicts: a bare aggregation's value ([`Target::Numeric`]) or the truth of a
/// condition ([`Target::Binary`], the label of a classification training table).
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// The aggregation's raw value is the label.
    Numeric(Condition),
    /// The condition's truth is the label: 1.0 when it holds, 0.0 when it does not.
    Binary(Condition),
}

impl Target {
    /// The target's condition — its aggregation and window either way.
    #[must_use]
    pub fn condition(&self) -> &Condition {
        match self {
            Target::Numeric(c) | Target::Binary(c) => c,
        }
    }
}

/// A parsed predictive query: what to predict about which entity, under which filter.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveQuery {
    /// The label definition.
    pub target: Target,
    /// The entity table's name (`FOR EACH table.column`).
    pub entity_table: String,
    /// The entity table's primary key column name.
    pub entity_key: String,
    /// The optional `WHERE` condition an entity must satisfy at an anchor to contribute a row.
    pub entity_filter: Option<Condition>,
}

// ─── Errors ─────────────────────────────────────────────────────────────────────

/// Every way a query can be refused. Parse-time variants carry `pos`, the byte offset into the
/// query text where the violation sits; table-side variants (raised by
/// [`crate::pquery::table::training_table`]) describe a query/table mismatch instead.
#[derive(Clone, Debug, PartialEq)]
pub enum QueryError {
    /// Syntax: the wrong token (or end of input) where something else was due.
    UnexpectedToken {
        /// The byte offset into the query text where the token sits (text length at EOF).
        pos: usize,
        /// The token text actually found there (`end of input` at EOF).
        found: String,
        /// What the parser expected at that offset.
        expected: String,
    },
    /// An integer literal does not fit in `i64` (kumo's `INT` is `i64` too).
    NumberOutOfRange {
        /// The byte offset where the literal starts.
        pos: usize,
    },
    /// The query's time unit is `months`, which this slice does not support.
    MonthsUnit {
        /// The byte offset where the unit word starts.
        pos: usize,
    },
    /// The named table is not in the schema.
    UnknownTable {
        /// The byte offset where the table's name starts.
        pos: usize,
        /// The table name the schema does not define.
        name: String,
    },
    /// The named column is not in its table.
    UnknownColumn {
        /// The byte offset where the qualified column starts.
        pos: usize,
        /// The table the column was looked up in.
        table: String,
        /// The column name the table does not define.
        column: String,
    },
    /// `FOR EACH table.column` named a column that is not the table's primary key.
    EntityNotPrimaryKey {
        /// The byte offset where the entity column's name starts.
        pos: usize,
        /// The entity table.
        table: String,
        /// The column named after `FOR EACH`, which is not the primary key.
        column: String,
    },
    /// The aggregated table has no edge to the entity table, so its rows cannot be attached to
    /// the entities.
    NoEdgeToEntity {
        /// The byte offset where the aggregated table's name starts.
        pos: usize,
        /// The aggregated table.
        table: String,
        /// The entity table it has no edge to.
        entity_table: String,
    },
    /// The target's window does not look forward: start and end must be non-negative with
    /// start strictly below end (a start of `-INF` is all history, i.e. the past).
    TargetWindowNotForward {
        /// The byte offset where the window's start bound sits.
        pos: usize,
    },
    /// The entity filter's window does not look back: end must be at most 0.
    FilterWindowNotBackward {
        /// The byte offset where the window's start bound sits.
        pos: usize,
    },
    /// `SUM`/`AVG`/`MIN`/`MAX` named a column that is not `Numeric`.
    ColumnNotNumeric {
        /// The byte offset where the qualified column starts.
        pos: usize,
        /// The table holding the non-numeric column.
        table: String,
        /// The non-numeric column's name.
        column: String,
    },
    /// `table.*` was used with an aggregation other than `COUNT`.
    WildcardWithoutCount {
        /// The byte offset where the aggregated table's name starts.
        pos: usize,
    },
    // Table-side: the query text has no position for these.
    /// The query or an edge references a table or column the schema does not define, or a
    /// hand-built query violates a rule [`parse`] enforces.
    BadSchema {
        /// The specific inconsistency.
        reason: String,
    },
    /// A table's data does not line up with its definition (row counts differ).
    BadTableData {
        /// The table whose data is inconsistent.
        table: String,
        /// The specific inconsistency.
        reason: String,
    },
    /// A temporal query needs the named table's time column, and the table has none.
    MissingTimeColumn {
        /// The table whose time column is absent.
        table: String,
    },
    /// The query aggregates a table that has no edge to the entity table.
    MissingEdge {
        /// The table the query aggregates.
        src_table: String,
        /// The entity table it has no edge to.
        dst_table: String,
    },
    /// The [`crate::pquery::table::AnchorPlan`] is degenerate (non-positive spacing, negative
    /// horizon, fractions outside `[0, 1]` or summing above 1).
    BadAnchorPlan {
        /// The specific degeneracy.
        reason: String,
    },
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QueryError::UnexpectedToken {
                pos,
                found,
                expected,
            } => {
                write!(f, "at byte {pos}: expected {expected}, found {found}")
            }
            QueryError::NumberOutOfRange { pos } => {
                write!(f, "at byte {pos}: integer literal out of range for i64")
            }
            QueryError::MonthsUnit { pos } => write!(
                f,
                "at byte {pos}: time unit 'months' is not supported; use 'days' or 'hours' \
                 (a calendar month is not a fixed length)"
            ),
            QueryError::UnknownTable { pos, name } => {
                write!(f, "at byte {pos}: unknown table '{name}'")
            }
            QueryError::UnknownColumn { pos, table, column } => {
                write!(f, "at byte {pos}: unknown column '{table}.{column}'")
            }
            QueryError::EntityNotPrimaryKey { pos, table, column } => write!(
                f,
                "at byte {pos}: '{table}.{column}' is not the primary key of '{table}'; \
                 FOR EACH must name the primary key"
            ),
            QueryError::NoEdgeToEntity {
                pos,
                table,
                entity_table,
            } => write!(
                f,
                "at byte {pos}: table '{table}' has no edge to the entity table \
                 '{entity_table}', so its rows cannot be attached to the entities"
            ),
            QueryError::TargetWindowNotForward { pos } => write!(
                f,
                "at byte {pos}: the target's window must look forward: start and end \
                 non-negative with start below end"
            ),
            QueryError::FilterWindowNotBackward { pos } => write!(
                f,
                "at byte {pos}: the filter's window must look back: end at most 0"
            ),
            QueryError::ColumnNotNumeric { pos, table, column } => write!(
                f,
                "at byte {pos}: column '{table}.{column}' is not numeric; SUM/AVG/MIN/MAX \
                 need a numeric column"
            ),
            QueryError::WildcardWithoutCount { pos } => {
                write!(f, "at byte {pos}: 'table.*' is only valid with COUNT")
            }
            QueryError::BadSchema { reason } => write!(f, "inconsistent query/schema: {reason}"),
            QueryError::BadTableData { table, reason } => {
                write!(f, "table '{table}' has inconsistent data: {reason}")
            }
            QueryError::MissingTimeColumn { table } => write!(
                f,
                "table '{table}' has no time column; a temporal aggregation over it cannot \
                 be evaluated"
            ),
            QueryError::MissingEdge {
                src_table,
                dst_table,
            } => write!(
                f,
                "no edge from '{src_table}' to '{dst_table}'; its rows cannot be attached \
                 to the entities"
            ),
            QueryError::BadAnchorPlan { reason } => write!(f, "bad anchor plan: {reason}"),
        }
    }
}

impl std::error::Error for QueryError {}

// ─── Lexer ──────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Int(i64),
    Num(f64),
    NegInf,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    LParen,
    RParen,
    Comma,
    Dot,
    Star,
}

#[derive(Clone, Debug)]
struct TokPos {
    tok: Tok,
    pos: usize,
}

/// Tokenise the whole text. Every consumed byte is ASCII, so byte offsets and char boundaries
/// coincide for everything the lexer touches; a non-ASCII byte is refused where it sits.
fn tokenize(text: &str) -> Result<Vec<TokPos>, QueryError> {
    let b = text.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let start = i;
        let c = b[i];
        let mut simple = |t: Tok| out.push(TokPos { tok: t, pos: start });
        match c {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'(' => {
                simple(Tok::LParen);
                i += 1;
            }
            b')' => {
                simple(Tok::RParen);
                i += 1;
            }
            b',' => {
                simple(Tok::Comma);
                i += 1;
            }
            b'.' => {
                simple(Tok::Dot);
                i += 1;
            }
            b'*' => {
                simple(Tok::Star);
                i += 1;
            }
            b'<' => {
                if b.get(i + 1) == Some(&b'=') {
                    simple(Tok::Le);
                    i += 2;
                } else {
                    simple(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if b.get(i + 1) == Some(&b'=') {
                    simple(Tok::Ge);
                    i += 2;
                } else {
                    simple(Tok::Gt);
                    i += 1;
                }
            }
            b'=' => {
                simple(Tok::Eq);
                i += 1;
            }
            b'!' => {
                if b.get(i + 1) == Some(&b'=') {
                    simple(Tok::Ne);
                    i += 2;
                } else {
                    return Err(QueryError::UnexpectedToken {
                        pos: start,
                        found: "!".to_string(),
                        expected: "a comparison operator (!= < <= > >= =)".to_string(),
                    });
                }
            }
            b'-' => {
                let rest = &b[start + 1..];
                if starts_with_ci(rest, b"inf") {
                    let word = if starts_with_ci(&rest[3..], b"inity") {
                        8
                    } else {
                        3
                    };
                    // word boundary: `-info` is not `-inf`
                    let after = rest.get(word);
                    if after.is_none_or(|&c| !(c.is_ascii_alphanumeric() || c == b'_')) {
                        out.push(TokPos {
                            tok: Tok::NegInf,
                            pos: start,
                        });
                        i = start + 1 + word;
                        continue;
                    }
                    return Err(QueryError::UnexpectedToken {
                        pos: start,
                        found: "-inf…".to_string(),
                        expected: "-INF or a negative number".to_string(),
                    });
                }
                if rest.first().is_some_and(u8::is_ascii_digit) {
                    i = lex_number(text, &mut out, start)?;
                    continue;
                }
                return Err(QueryError::UnexpectedToken {
                    pos: start,
                    found: "-".to_string(),
                    expected: "-INF or a negative number".to_string(),
                });
            }
            c if c.is_ascii_digit() => {
                i = lex_number(text, &mut out, start)?;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let mut j = i + 1;
                while b
                    .get(j)
                    .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
                {
                    j += 1;
                }
                out.push(TokPos {
                    tok: Tok::Ident(text[start..j].to_string()),
                    pos: start,
                });
                i = j;
            }
            _ => {
                let ch = text[start..].chars().next().unwrap_or('?');
                return Err(QueryError::UnexpectedToken {
                    pos: start,
                    found: ch.to_string(),
                    expected: "a query token".to_string(),
                });
            }
        }
    }
    Ok(out)
}

/// `slice` starts with `word`, ASCII-case-insensitively.
fn starts_with_ci(slice: &[u8], word: &[u8]) -> bool {
    slice.len() >= word.len()
        && slice[..word.len()]
            .iter()
            .zip(word)
            .all(|(a, w)| a.eq_ignore_ascii_case(w))
}

/// Lex a (possibly signed) integer or decimal at `start`, push it, and return the next index.
fn lex_number(text: &str, out: &mut Vec<TokPos>, start: usize) -> Result<usize, QueryError> {
    let b = text.as_bytes();
    let mut j = start;
    if b[j] == b'-' {
        j += 1;
    }
    while b.get(j).is_some_and(u8::is_ascii_digit) {
        j += 1;
    }
    let mut is_num = false;
    if b.get(j) == Some(&b'.') && b.get(j + 1).is_some_and(u8::is_ascii_digit) {
        is_num = true;
        j += 1;
        while b.get(j).is_some_and(u8::is_ascii_digit) {
            j += 1;
        }
    }
    let word = &text[start..j];
    let tok = if is_num {
        // decimal literals parse losslessly enough for a comparison constant
        Tok::Num(word.parse::<f64>().unwrap_or(f64::NAN))
    } else {
        match word.parse::<i64>() {
            Ok(v) => Tok::Int(v),
            Err(_) => return Err(QueryError::NumberOutOfRange { pos: start }),
        }
    };
    out.push(TokPos { tok, pos: start });
    Ok(j)
}

// ─── Parser ─────────────────────────────────────────────────────────────────────

/// One parsed aggregation: the [`Agg`] (with its fully qualified column) and the window, plus
/// the byte offsets validation reports.
struct ParsedAgg {
    agg: Agg,
    window: Window,
    table: String,
    column: String,
    table_pos: usize,
    window_pos: usize,
}

struct Parser<'a> {
    text: &'a str,
    toks: Vec<TokPos>,
    i: usize,
}

impl<'a> Parser<'a> {
    fn eof_pos(&self) -> usize {
        self.text.len()
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.i).map(|t| &t.tok)
    }

    fn pos(&self) -> usize {
        self.toks
            .get(self.i)
            .map_or_else(|| self.eof_pos(), |t| t.pos)
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<usize, QueryError> {
        match self.peek() {
            Some(Tok::Ident(name)) if name.eq_ignore_ascii_case(kw) => {
                let pos = self.pos();
                self.i += 1;
                Ok(pos)
            }
            _ => Err(self.wrong_token(&format!("'{kw}'"))),
        }
    }

    fn peek_keyword(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(name)) if name.eq_ignore_ascii_case(kw))
    }

    fn expect_tok(&mut self, want: &Tok, what: &str) -> Result<usize, QueryError> {
        if self.peek() == Some(want) {
            let pos = self.pos();
            self.i += 1;
            Ok(pos)
        } else {
            Err(self.wrong_token(what))
        }
    }

    fn wrong_token(&self, expected: &str) -> QueryError {
        let pos = self.pos();
        let found = match self.toks.get(self.i) {
            Some(t) => match &t.tok {
                Tok::Ident(s) => s.clone(),
                Tok::Int(v) => v.to_string(),
                Tok::Num(v) => v.to_string(),
                Tok::NegInf => "-INF".to_string(),
                t => t.clone().debug_name().to_string(),
            },
            None => "end of input".to_string(),
        };
        QueryError::UnexpectedToken {
            pos,
            found,
            expected: expected.to_string(),
        }
    }

    /// An identifier: `(table, column, table_pos, column_pos)` or `(table, "*", …)` for the
    /// wildcard form.
    fn fqn(&mut self) -> Result<(String, String, usize, usize), QueryError> {
        let (table, table_pos) = self.ident("a table name")?;
        self.expect_tok(&Tok::Dot, "'.' (a qualified table.column)")?;
        let col_pos = self.pos();
        let column = match self.peek() {
            Some(Tok::Star) => {
                self.i += 1;
                "*".to_string()
            }
            Some(Tok::Ident(_)) => self.ident("a column name")?.0,
            _ => return Err(self.wrong_token("a column name or '*'")),
        };
        Ok((table, column, table_pos, col_pos))
    }

    fn ident(&mut self, what: &str) -> Result<(String, usize), QueryError> {
        match self.peek() {
            Some(Tok::Ident(name)) => {
                let (name, pos) = (name.clone(), self.pos());
                self.i += 1;
                Ok((name, pos))
            }
            _ => Err(self.wrong_token(what)),
        }
    }

    /// One window bound: an integer or `-INF` ([`ALL_HISTORY`]).
    fn window_start(&mut self) -> Result<(i64, usize), QueryError> {
        let pos = self.pos();
        match self.peek() {
            Some(Tok::NegInf) => {
                self.i += 1;
                Ok((ALL_HISTORY, pos))
            }
            Some(Tok::Int(v)) => {
                let v = *v;
                self.i += 1;
                Ok((v, pos))
            }
            _ => Err(self.wrong_token("an integer or -INF (the window's start)")),
        }
    }

    /// The window's end: an integer (kumo's grammar ends on `INT`, never `-INF`).
    fn window_end(&mut self) -> Result<(i64, usize), QueryError> {
        let pos = self.pos();
        match self.peek() {
            Some(Tok::Int(v)) => {
                let v = *v;
                self.i += 1;
                Ok((v, pos))
            }
            _ => Err(self.wrong_token("an integer (the window's end)")),
        }
    }

    /// The optional trailing time unit; absent means [`TimeUnit::Days`], as in kumo.
    fn optional_unit(&mut self) -> Result<TimeUnit, QueryError> {
        if self.peek() != Some(&Tok::Comma) {
            return Ok(TimeUnit::Days);
        }
        self.i += 1;
        let pos = self.pos();
        let (name, _) = self.ident("a time unit (days or hours)")?;
        match name.to_ascii_lowercase().as_str() {
            "days" => Ok(TimeUnit::Days),
            "hours" => Ok(TimeUnit::Hours),
            "months" => Err(QueryError::MonthsUnit { pos }),
            _ => Err(QueryError::UnexpectedToken {
                pos,
                found: name,
                expected: "a time unit (days or hours)".to_string(),
            }),
        }
    }

    /// `AGG ( table.column | table.* , start , end [, unit] )`
    fn parse_agg(&mut self) -> Result<ParsedAgg, QueryError> {
        let (name, name_pos) = self.ident("an aggregation (COUNT, SUM, AVG, MIN or MAX)")?;
        let agg_word = name.to_ascii_lowercase();
        if !matches!(agg_word.as_str(), "count" | "sum" | "avg" | "min" | "max") {
            return Err(QueryError::UnexpectedToken {
                pos: name_pos,
                found: name,
                expected: "an aggregation (COUNT, SUM, AVG, MIN or MAX)".to_string(),
            });
        }
        self.expect_tok(&Tok::LParen, "'(' after the aggregation name")?;
        let (table, column, table_pos, _) = self.fqn()?;
        let fqn = format!("{table}.{column}");
        self.expect_tok(&Tok::Comma, "',' (the aggregation's time window)")?;
        let (start, window_pos) = self.window_start()?;
        self.expect_tok(&Tok::Comma, "',' between the window's bounds")?;
        let (end, _) = self.window_end()?;
        let unit = self.optional_unit()?;
        self.expect_tok(&Tok::RParen, "')' after the window")?;
        let agg = match agg_word.as_str() {
            "count" => Agg::Count(fqn),
            "sum" => Agg::Sum(fqn),
            "avg" => Agg::Avg(fqn),
            "min" => Agg::Min(fqn),
            _ => Agg::Max(fqn),
        };
        Ok(ParsedAgg {
            agg,
            window: Window { start, end, unit },
            table,
            column,
            table_pos,
            window_pos,
        })
    }

    /// A comparison operator, if the next token is one.
    fn try_cmp(&mut self) -> Option<CmpOp> {
        let op = match self.peek()? {
            Tok::Lt => CmpOp::Lt,
            Tok::Le => CmpOp::Le,
            Tok::Gt => CmpOp::Gt,
            Tok::Ge => CmpOp::Ge,
            Tok::Eq => CmpOp::Eq,
            Tok::Ne => CmpOp::Ne,
            _ => return None,
        };
        self.i += 1;
        Some(op)
    }

    /// The comparison constant: an integer or decimal literal.
    fn constant(&mut self) -> Result<f64, QueryError> {
        match self.peek() {
            Some(Tok::Int(v)) => {
                // exact within ±2^53; query constants are human-scale, and the grammar's
                // constant is already an untyped literal
                let c = *v as f64;
                self.i += 1;
                Ok(c)
            }
            Some(Tok::Num(v)) => {
                let c = *v;
                self.i += 1;
                Ok(c)
            }
            _ => Err(self.wrong_token("a number (the comparison constant)")),
        }
    }

    /// `AGG(...) [op number]` — the target. A bare aggregation is [`Target::Numeric`]; with a
    /// comparison it is [`Target::Binary`].
    fn parse_target(&mut self) -> Result<(Target, ParsedAgg), QueryError> {
        let pa = self.parse_agg()?;
        if let Some(op) = self.try_cmp() {
            let constant = self.constant()?;
            let target = Target::Binary(Condition {
                agg: pa.agg.clone(),
                window: pa.window,
                op,
                constant,
            });
            Ok((target, pa))
        } else {
            let target = Target::Numeric(Condition {
                agg: pa.agg.clone(),
                window: pa.window,
                op: CmpOp::Eq,
                constant: 0.0,
            });
            Ok((target, pa))
        }
    }

    /// `AGG(...) op number` — a filter condition (the comparison is required there).
    fn parse_condition(&mut self) -> Result<(Condition, ParsedAgg), QueryError> {
        let pa = self.parse_agg()?;
        let op = self
            .try_cmp()
            .ok_or_else(|| self.wrong_token("a comparison operator (< <= > >= = !=)"))?;
        let constant = self.constant()?;
        Ok((
            Condition {
                agg: pa.agg.clone(),
                window: pa.window,
                op,
                constant,
            },
            pa,
        ))
    }
}

impl Tok {
    fn debug_name(&self) -> &'static str {
        match self {
            Tok::Ident(_) => "an identifier",
            Tok::Int(_) => "an integer",
            Tok::Num(_) => "a number",
            Tok::NegInf => "-INF",
            Tok::Lt => "<",
            Tok::Le => "<=",
            Tok::Gt => ">",
            Tok::Ge => ">=",
            Tok::Eq => "=",
            Tok::Ne => "!=",
            Tok::LParen => "(",
            Tok::RParen => ")",
            Tok::Comma => ",",
            Tok::Dot => ".",
            Tok::Star => "*",
        }
    }
}

// ─── Validation ─────────────────────────────────────────────────────────────────

/// Which window direction a condition must look: the target forward, the filter back.
enum Dir {
    Target,
    Filter,
}

/// Validate one parsed aggregation against the schema: table and column exist, the column kind
/// matches the aggregation, the window looks the right way, and an edge connects the table to
/// the entity table.
fn validate_agg(
    pa: &ParsedAgg,
    schema: &Schema,
    entity_table: &str,
    dir: Dir,
) -> Result<(), QueryError> {
    let ti = schema
        .table_index(&pa.table)
        .ok_or_else(|| QueryError::UnknownTable {
            pos: pa.table_pos,
            name: pa.table.clone(),
        })?;
    if pa.column == "*" {
        if pa.agg.reads_column() {
            return Err(QueryError::WildcardWithoutCount { pos: pa.table_pos });
        }
    } else {
        let ci = schema
            .column_index(ti, &pa.column)
            .ok_or_else(|| QueryError::UnknownColumn {
                pos: pa.table_pos,
                table: pa.table.clone(),
                column: pa.column.clone(),
            })?;
        if pa.agg.reads_column() && schema.tables[ti].columns[ci].kind != ColumnKind::Numeric {
            return Err(QueryError::ColumnNotNumeric {
                pos: pa.table_pos,
                table: pa.table.clone(),
                column: pa.column.clone(),
            });
        }
    }
    match dir {
        Dir::Target => {
            let w = &pa.window;
            if !(w.start >= 0 && w.end >= 0 && w.start < w.end) {
                return Err(QueryError::TargetWindowNotForward { pos: pa.window_pos });
            }
        }
        Dir::Filter => {
            if pa.window.end > 0 {
                return Err(QueryError::FilterWindowNotBackward { pos: pa.window_pos });
            }
        }
    }
    if schema.edge_index(&pa.table, entity_table).is_none() {
        return Err(QueryError::NoEdgeToEntity {
            pos: pa.table_pos,
            table: pa.table.clone(),
            entity_table: entity_table.to_string(),
        });
    }
    Ok(())
}

/// Parse one predictive query against `schema`.
///
/// # Errors
///
/// Every violation — syntactic or semantic — is a [`QueryError`] carrying the byte offset of
/// the offending text.
pub fn parse(text: &str, schema: &Schema) -> Result<PredictiveQuery, QueryError> {
    let toks = tokenize(text)?;
    let mut p = Parser { text, toks, i: 0 };

    p.expect_keyword("predict")?;
    let (target, target_agg) = p.parse_target()?;
    p.expect_keyword("for")?;
    p.expect_keyword("each")?;
    let (entity_table, entity_key, entity_table_pos, entity_key_pos) = p.fqn()?;

    let entity_filter = if p.peek_keyword("where") {
        p.i += 1;
        let (cond, pa) = p.parse_condition()?;
        validate_agg(&pa, schema, &entity_table, Dir::Filter)?;
        Some(cond)
    } else {
        None
    };
    if p.i != p.toks.len() {
        return Err(p.wrong_token("'where' or the end of the query"));
    }

    // The entity must be the primary key of a known table.
    let eti = schema
        .table_index(&entity_table)
        .ok_or_else(|| QueryError::UnknownTable {
            pos: entity_table_pos,
            name: entity_table.clone(),
        })?;
    if schema.tables[eti].primary_key != entity_key {
        return Err(QueryError::EntityNotPrimaryKey {
            pos: entity_key_pos,
            table: entity_table.clone(),
            column: entity_key.clone(),
        });
    }
    validate_agg(&target_agg, schema, &entity_table, Dir::Target)?;

    Ok(PredictiveQuery {
        target,
        entity_table,
        entity_key,
        entity_filter,
    })
}

// ─── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// The shop-shaped schema the tests share: customers <- orders, plus an unrelated
    /// `clicks` table with no edge to customers.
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

    const KUMO: &str = "PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH customers.customer_id \
                        WHERE COUNT(orders.*, -90, 0, days) > 0";

    #[test]
    fn kumo_sentence_parses() {
        let q = parse(KUMO, &shop()).expect("the kumo sentence must parse");
        assert_eq!(q.entity_table, "customers");
        assert_eq!(q.entity_key, "customer_id");
        let c = q.target.condition();
        assert_eq!(c.agg, Agg::Count("orders.*".to_string()));
        assert_eq!(
            c.window,
            Window {
                start: 0,
                end: 30,
                unit: TimeUnit::Days
            }
        );
        assert_eq!(c.op, CmpOp::Gt);
        assert_eq!(c.constant, 0.0);
        assert!(matches!(q.target, Target::Binary(_)));
        let f = q.entity_filter.expect("the kumo sentence has a filter");
        assert_eq!(f.agg, Agg::Count("orders.*".to_string()));
        assert_eq!(
            f.window,
            Window {
                start: -90,
                end: 0,
                unit: TimeUnit::Days
            }
        );
        assert_eq!(f.op, CmpOp::Gt);
        assert_eq!(f.constant, 0.0);
    }

    #[test]
    fn case_and_whitespace_are_free() {
        let text = "  predict\n  count( orders.* , 0 ,30 )  >\t2.5\n  FOR each \
                    customers.customer_id WHERE SUM( orders.amount, -inf, 0, HOURS ) <= 10.5";
        let q = parse(text, &shop()).expect("case/whitespace variant must parse");
        let c = q.target.condition();
        assert_eq!(c.agg, Agg::Count("orders.*".to_string()));
        assert_eq!(
            c.window,
            Window {
                start: 0,
                end: 30,
                unit: TimeUnit::Days
            }
        );
        assert_eq!(c.op, CmpOp::Gt);
        assert_eq!(c.constant, 2.5);
        let f = q.entity_filter.expect("filter present");
        assert_eq!(f.agg, Agg::Sum("orders.amount".to_string()));
        assert_eq!(
            f.window,
            Window {
                start: ALL_HISTORY,
                end: 0,
                unit: TimeUnit::Hours
            }
        );
        assert_eq!(f.op, CmpOp::Le);
        assert_eq!(f.constant, 10.5);
    }

    #[test]
    fn bare_aggregation_is_numeric() {
        let q = parse(
            "predict count(orders.*, 0, 30) for each customers.customer_id",
            &shop(),
        )
        .expect("bare aggregation must parse");
        assert!(matches!(q.target, Target::Numeric(_)));
        assert!(q.entity_filter.is_none());
        // the unit argument is optional and defaults to days
        assert_eq!(q.target.condition().window.unit, TimeUnit::Days);
    }

    #[test]
    fn numeric_target_is_the_raw_value_and_negative_constants_parse() {
        let q = parse(
            "predict AVG(orders.amount, 0, 7, days) > -1.5 for each customers.customer_id",
            &shop(),
        )
        .expect("numeric-style condition must parse");
        let c = q.target.condition();
        assert_eq!(c.agg, Agg::Avg("orders.amount".to_string()));
        assert_eq!(c.constant, -1.5);
    }

    #[test]
    fn months_is_refused_by_name() {
        let err = parse(
            "predict count(orders.*, 0, 1, months) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("months must be refused");
        assert!(matches!(err, QueryError::MonthsUnit { pos: 30 }));
        assert!(
            err.to_string().contains("months"),
            "the error must name the refusal: {err}"
        );
    }

    #[test]
    fn entity_must_be_the_primary_key() {
        let err = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.region",
            &shop(),
        )
        .expect_err("a non-primary-key entity must be refused");
        assert_eq!(
            err,
            QueryError::EntityNotPrimaryKey {
                pos: 54,
                table: "customers".to_string(),
                column: "region".to_string(),
            }
        );
    }

    #[test]
    fn unknown_tables_and_columns_are_refused_with_positions() {
        let err = parse(
            "predict count(widgets.*, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("unknown target table");
        assert!(matches!(err, QueryError::UnknownTable { pos: 14, .. }));

        let err = parse(
            "predict sum(orders.vat, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("unknown column");
        assert!(matches!(err, QueryError::UnknownColumn { pos: 12, .. }));

        let err = parse(
            "predict count(orders.*, 0, 30) > 0 for each widgets.customer_id",
            &shop(),
        )
        .expect_err("unknown entity table");
        assert!(matches!(err, QueryError::UnknownTable { pos: 44, .. }));
    }

    #[test]
    fn sum_over_a_categorical_column_is_refused() {
        let err = parse(
            "predict sum(orders.channel, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("SUM over a categorical column");
        assert!(matches!(err, QueryError::ColumnNotNumeric { pos: 12, .. }));
    }

    #[test]
    fn wildcard_is_count_only() {
        let err = parse(
            "predict min(orders.*, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("MIN over table.*");
        assert!(matches!(err, QueryError::WildcardWithoutCount { pos: 12 }));
    }

    #[test]
    fn target_without_an_edge_is_refused() {
        let err = parse(
            "predict count(clicks.*, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("clicks has no edge to customers");
        assert!(matches!(err, QueryError::NoEdgeToEntity { pos: 14, .. }));
        assert!(err.to_string().contains("clicks"));
    }

    #[test]
    fn target_window_must_look_forward() {
        for text in [
            // negative start
            "predict count(orders.*, -10, 30) > 0 for each customers.customer_id",
            // all history is the past
            "predict count(orders.*, -INF, 30) > 0 for each customers.customer_id",
            // start at or past end
            "predict count(orders.*, 30, 30) > 0 for each customers.customer_id",
            "predict count(orders.*, 40, 30) > 0 for each customers.customer_id",
            // negative end
            "predict count(orders.*, 0, -30) > 0 for each customers.customer_id",
        ] {
            let err =
                parse(text, &shop()).expect_err("a non-forward target window must be refused");
            assert!(
                matches!(err, QueryError::TargetWindowNotForward { .. }),
                "wrong error for {text}: {err}"
            );
        }
    }

    #[test]
    fn filter_window_must_look_back() {
        let err = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id \
             where count(orders.*, -90, 10, days) > 0",
            &shop(),
        )
        .expect_err("a forward-looking filter must be refused");
        assert!(matches!(err, QueryError::FilterWindowNotBackward { .. }));
    }

    #[test]
    fn syntax_errors_carry_positions() {
        let err = parse(
            "predict cout(orders.*, 0, 30) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("misspelled aggregation");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 8, .. }));

        let err = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers customer_id",
            &shop(),
        )
        .expect_err("missing dot");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 54, .. }));

        let err = parse(
            "predict count(orders.*, 0, 30) > for each customers.customer_id",
            &shop(),
        )
        .expect_err("missing constant");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 33, .. }));

        let err = parse(
            "predict count(orders.*, 0, 30) > 0 for each customers.customer_id extra",
            &shop(),
        )
        .expect_err("trailing garbage");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 66, .. }));

        let err = parse("", &shop()).expect_err("empty input");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 0, .. }));

        let err = parse("predict count(orders.*, 0, 30) > 0 for each customers.customer_id where count(orders.*, -90, 0)",
            &shop())
            .expect_err("filter without a comparison");
        assert!(matches!(err, QueryError::UnexpectedToken { pos: 95, .. }));
    }

    #[test]
    fn integer_overflow_is_refused() {
        let err = parse(
            "predict count(orders.*, 0, 99999999999999999999) > 0 for each customers.customer_id",
            &shop(),
        )
        .expect_err("window end beyond i64");
        assert!(matches!(err, QueryError::NumberOutOfRange { pos: 27 }));
    }

    #[test]
    fn schema_helpers_find_what_tests_expect() {
        let s = shop();
        assert_eq!(s.table_index("orders"), Some(1));
        assert_eq!(s.table_index("nope"), None);
        assert_eq!(s.edge_index("orders", "customers"), Some(0));
        assert_eq!(s.edge_index("clicks", "customers"), None);
        assert_eq!(s.numeric_data_pos(0, "age"), Some(0));
        assert_eq!(s.numeric_data_pos(0, "region"), None);
        assert_eq!(s.numeric_data_pos(1, "amount"), Some(0));
    }
}
