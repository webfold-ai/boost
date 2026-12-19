//! The boost arm of webfold-research X-kumo-h2h-001: the same predictive query
//! as the kumo arm, from the same raw parquet tables on disk to predictions on
//! the same test rows, scored outside the timed region.
//!
//! Stages timed with [`std::time::Instant`], in the protocol's boundary order:
//! `load` (the raw tables read here through the `parquet` dev-dependency, ids
//! mapped to dense `u32` keys, times to epoch seconds), `ingest` (the link
//! store the pquery windows read through — built inside
//! [`boost::pquery::training_table`], so its time is bundled there rather than
//! measured twice), `train_table` ([`boost::pquery::training_table`] over
//! anchors whose label windows end at or before the validation timestamp,
//! plus the validation anchor itself), `search` ([`boost::plan::search`] over
//! the protocol's space: `max_depth` 4/6, `learning_rate` 0.05/0.1, `lambda`
//! 1/10, `n_rounds` 300), `train` (the best space entry with early stopping,
//! patience 20, on the time-ordered validation stage). The raw `f64` feature
//! columns are freed as soon as each is binned — each column's quantile edges
//! are fit on the train rows and the train and valid rows are binned straight
//! into their own vectors ([`boost::pquery::table::binned_train_valid`]), the
//! training table's test rows never binned: the scoring table reads the same
//! edges. The raw tables move into the builder's `Tables` rather than being
//! cloned beside the originals. Peak RSS, the
//! one-minute load average and the GPU memory in use are printed with each
//! stage and written to `record.json`; the final model's score on the
//! validation rows prints as `VALID_METRIC` (`roc_auc` for a binary target,
//! `nmae` — mean absolute error over the training labels' standard deviation,
//! ddof 1 — for a numeric one) and lands in `record.json` beside the feature
//! families; the predictions land as parquet beside
//! it with the same three columns as the kumo arm (`entity`, `anchor_time`,
//! `prediction`).
//!
//! The as-of cut follows RelBench's read of each table: a row is in a table
//! at a timestamp only when the table has no time column or its time is at
//! or before it (the task SQL's `u.CreationDate <= t.timestamp`). Both the
//! training rows and the scored rows keep only the entities that exist at
//! their own anchor — without it the arm scores users created after the
//! test timestamp, rows the label file does not carry, and the protocol's
//! R-4 row check voids the comparison.
//!
//! The schema argument is the research worktree's YAML file; the parser below
//! reads the subset those files use (2-space indent maps, `- ` lists of maps,
//! flow lists, quoted or plain scalars, integer values, `#` comments). The
//! schema is the only input besides the parquet files: no dataset or column
//! name is baked into this example. The top-level `boost_features` key (a flow
//! list or a comma-separated string of family names) picks the training
//! features' families; `--families` on the command line overrides it; with
//! neither the builder's default (`entity`, `child`) runs. Run:
//!
//! ```sh
//! cargo run --release --example h2h_arm -- --dataset rel-stack \
//!     --schema <research worktree>/evidence/X-kumo-h2h-001/schemas/rel-stack.yaml \
//!     --task user-badge --seed 1 --out-dir <run dir>
//! ```
//!
//! Smoke, not a measurement: every stage line and record is labelled a smoke
//! by the runner (`scripts/run.py`).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use boost::plan::{self, EarlyStop, Plan, SearchSpace};
use boost::pquery::{
    AnchorPlan, ColumnDef, ColumnKind, EdgeDef, Schema, SplitStage, TableData, TableDef, Tables,
    TrainingTable, anchors, parse,
    table::{FeatureSet, binned_train_valid, training_table_with},
};
use boost::{Loss, apply_quantile_edges};

const DAY: i64 = 86_400;
/// Nudges a fraction cut between two adjacent anchors: [`AnchorPlan::stages`]
/// compares `anchor <= end`, so a cut must sit strictly above the last anchor
/// it leaves behind.
const STAGE_EPS: f64 = 1e-9;

// ─── YAML subset ────────────────────────────────────────────────────────────────

/// A parsed YAML-subset node: an ordered map, a sequence or a scalar string.
#[derive(Clone, Debug)]
enum Yaml {
    Map(Vec<(String, Yaml)>),
    Seq(Vec<Yaml>),
    Scalar(String),
}

impl Yaml {
    fn get(&self, key: &str) -> Option<&Yaml> {
        match self {
            Yaml::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn str(&self, key: &str) -> String {
        match self.get(key) {
            Some(Yaml::Scalar(s)) => s.trim_matches('"').to_string(),
            other => panic!("schema: key {key:?} missing or not a scalar (got {other:?})"),
        }
    }

    fn opt_str(&self, key: &str) -> Option<String> {
        match self.get(key) {
            Some(Yaml::Scalar(s)) if s != "FILL" && !s.is_empty() => {
                Some(s.trim_matches('"').to_string())
            }
            _ => None,
        }
    }

    fn i64(&self, key: &str) -> i64 {
        self.str(key)
            .parse()
            .unwrap_or_else(|_| panic!("schema: {key:?} is not an integer"))
    }

    fn seq(&self, key: &str) -> &[Yaml] {
        match self.get(key) {
            Some(Yaml::Seq(v)) => v,
            other => panic!("schema: key {key:?} missing or not a list (got {other:?})"),
        }
    }
}

/// Parse the schema file: every meaningful line is `indent + key:` or
/// `indent + key: value` or `indent + "- key: value"` (a list of maps).
fn parse_yaml(text: &str) -> Yaml {
    let lines: Vec<(usize, String)> = text
        .lines()
        .filter_map(|line| {
            let cut = line.split('#').next().unwrap_or("").trim_end();
            if cut.trim().is_empty() {
                return None;
            }
            Some((
                cut.len() - cut.trim_start().len(),
                cut.trim_start().to_string(),
            ))
        })
        .collect();
    let (value, used) = parse_block(&lines, 0, 0);
    assert_eq!(used, lines.len(), "schema: trailing unparsed lines");
    value
}

/// Parse the block of lines at `indent` starting at `pos`; return the node and
/// the number of lines consumed.
fn parse_block(lines: &[(usize, String)], pos: usize, indent: usize) -> (Yaml, usize) {
    if pos < lines.len() && lines[pos].1.starts_with("- ") {
        let mut items = Vec::new();
        let mut i = pos;
        while i < lines.len() && lines[i].0 == indent && lines[i].1.starts_with("- ") {
            let body: &str = &lines[i].1[2..];
            let (key, rest) = body.split_once(':').expect("schema: list item without key");
            let mut entries = vec![(key.trim().to_string(), scalar(rest))];
            let mut j = i + 1;
            while j < lines.len() && lines[j].0 > indent && !lines[j].1.starts_with("- ") {
                let (sub, used) = parse_block(lines, j, lines[j].0);
                if let Yaml::Map(sub_entries) = sub {
                    entries.extend(sub_entries);
                }
                j += used;
            }
            items.push(Yaml::Map(entries));
            i = j;
        }
        return (Yaml::Seq(items), i - pos);
    }
    let mut entries: Vec<(String, Yaml)> = Vec::new();
    let mut i = pos;
    while i < lines.len() && lines[i].0 == indent {
        let body = &lines[i].1;
        let (key, rest) = match body.split_once(':') {
            Some(kv) => kv,
            None => panic!("schema: expected key: value, got {body:?}"),
        };
        let rest = rest.trim();
        let mut used = 1;
        let value = if rest.is_empty() {
            let child_indent = lines.get(i + 1).map_or(0, |(ci, _)| *ci);
            if child_indent > indent {
                let (node, consumed) = parse_block(lines, i + 1, child_indent);
                used += consumed;
                node
            } else {
                Yaml::Scalar(String::new())
            }
        } else {
            scalar(rest)
        };
        entries.push((key.trim().to_string(), value));
        i += used;
    }
    (Yaml::Map(entries), i - pos)
}

/// One scalar: quoted string, flow list `[a, b]`, or a bare word.
fn scalar(text: &str) -> Yaml {
    let text = text.trim();
    if text.starts_with('[') && text.ends_with(']') {
        let inner = &text[1..text.len() - 1];
        let items: Vec<Yaml> = inner
            .split(',')
            .map(|s| Yaml::Scalar(s.trim().trim_matches('"').to_string()))
            .filter(|s| !matches!(s, Yaml::Scalar(v) if v.is_empty()))
            .collect();
        return Yaml::Seq(items);
    }
    Yaml::Scalar(text.trim_matches('"').to_string())
}

// ─── Schema ─────────────────────────────────────────────────────────────────────

struct TaskSpec {
    pql: String,
    entity_table: String,
    window_days: i64,
    train_ts: i64,
    val_ts: i64,
    test_ts: i64,
    /// Our arm's anchor plan: `count` anchors every `spacing_days`, the last
    /// at the validation timestamp (both recorded in the schema).
    anchor_spacing_days: i64,
    anchor_count: i64,
    /// The schema's `boost_features` family names, when the key is there;
    /// `--families` overrides it, and with neither the builder's default runs.
    boost_features: Option<Vec<String>>,
}

fn load_schema(path: &Path, task_name: &str) -> (Schema, TaskSpec, PathBuf) {
    let root = parse_yaml(
        &std::fs::read_to_string(path).unwrap_or_else(|e| panic!("schema {}: {e}", path.display())),
    );
    let data_dir = PathBuf::from(root.str("data_dir"));

    let mut tables = Vec::new();
    let Some(Yaml::Map(table_entries)) = root.get("tables") else {
        panic!("schema: no tables map");
    };
    for (name, spec) in table_entries {
        tables.push(TableDef {
            name: name.clone(),
            primary_key: spec.str("pkey"),
            time_column: spec.opt_str("time_column"),
            columns: spec
                .seq("numeric_features")
                .iter()
                .map(|f| match f {
                    Yaml::Scalar(s) => ColumnDef {
                        name: s.trim_matches('"').to_string(),
                        kind: ColumnKind::Numeric,
                    },
                    _ => panic!("schema: numeric_features must be a flow list"),
                })
                .collect(),
        });
    }
    let edges = root
        .seq("edges")
        .iter()
        .map(|e| EdgeDef {
            src_table: e.str("src_table"),
            fkey: e.str("fkey"),
            dst_table: e.str("dst_table"),
        })
        .collect();

    let task = root
        .get("tasks")
        .expect("schema: no tasks map")
        .get(task_name)
        .unwrap_or_else(|| panic!("schema: no task {task_name:?}"));
    let ts = task.get("timestamps").expect("schema: task timestamps");
    let boost_anchors = root.get("boost_anchors").expect("schema: boost_anchors");
    let boost_features = root.get("boost_features").map(|y| match y {
        Yaml::Seq(items) => items
            .iter()
            .map(|f| match f {
                Yaml::Scalar(s) => s.trim_matches('"').to_string(),
                _ => panic!("schema: boost_features must be a flow list of family names"),
            })
            .collect(),
        Yaml::Scalar(s) => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => panic!("schema: boost_features must be a flow list or a comma-separated string"),
    });
    let spec = TaskSpec {
        pql: task.str("pql"),
        entity_table: task.str("entity_table"),
        window_days: task.i64("window_days"),
        train_ts: ts_epoch(&ts.str("train")),
        val_ts: ts_epoch(&ts.str("val")),
        test_ts: ts_epoch(&ts.str("test")),
        anchor_spacing_days: boost_anchors.i64("spacing_days"),
        anchor_count: boost_anchors.i64("count"),
        boost_features,
    };
    (Schema { tables, edges }, spec, data_dir)
}

/// "2020-10-01" -> epoch seconds, UTC (the schemas carry date-only stamps).
fn ts_epoch(date: &str) -> i64 {
    let bits: Vec<i64> = date.split('-').map(|b| b.parse().unwrap_or(0)).collect();
    assert_eq!(
        bits.len(),
        3,
        "schema: timestamps are YYYY-MM-DD, got {date:?}"
    );
    days_from_civil(bits[0], bits[1], bits[2]) * DAY
}

/// Howard Hinnant's civil date-to-days; UTC.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

// ─── Parquet reading (the `parquet` dev-dependency, no arrow) ───────────────────

/// One parquet column's decoded values: the non-null values plus the
/// definition level of every record, so callers can rebuild row alignment.
struct ColumnValues {
    is_double: bool,
    i64s: Vec<i64>,
    f64s: Vec<f64>,
    def_levels: Option<Vec<i16>>,
    max_def: i16,
}

impl ColumnValues {
    /// One entry per record row: `None` where the record is null (features
    /// map those to 0.0, foreign keys to the null-parent slot).
    fn expanded(&self) -> Vec<Option<f64>> {
        match &self.def_levels {
            None => {
                let n = if self.is_double {
                    self.f64s.len()
                } else {
                    self.i64s.len()
                };
                (0..n)
                    .map(|i| {
                        Some(if self.is_double {
                            self.f64s[i]
                        } else {
                            self.i64s[i] as f64
                        })
                    })
                    .collect()
            }
            Some(defs) => {
                let mut ints = self.i64s.iter();
                let mut dbls = self.f64s.iter();
                defs.iter()
                    .map(|&d| {
                        if d == self.max_def {
                            if self.is_double {
                                Some(dbls.next().copied().expect("values align with levels"))
                            } else {
                                Some(ints.next().map(|&v| v as f64).expect("values align"))
                            }
                        } else {
                            None
                        }
                    })
                    .collect()
            }
        }
    }
}

/// Read one column of a parquet file as its raw typed values. Physical types
/// INT64/INT32/DOUBLE are accepted (INT32 widens losslessly through `i64`);
/// anything else (strings, nested types) stops the run with the type named.
fn read_column(
    reader: &parquet::file::serialized_reader::SerializedFileReader<File>,
    name: &str,
) -> ColumnValues {
    use parquet::basic::Type as Physical;
    use parquet::column::reader::ColumnReader;
    use parquet::file::reader::FileReader;

    let descr = reader.metadata().file_metadata().schema_descr();
    let idx = (0..descr.num_columns())
        .find(|&i| descr.column(i).name() == name)
        .unwrap_or_else(|| panic!("parquet: no column {name:?}"));
    let col_descr = descr.column(idx);
    let physical = col_descr.physical_type();

    let is_double = physical == Physical::DOUBLE;
    let mut i64s: Vec<i64> = Vec::new();
    let mut f64s: Vec<f64> = Vec::new();
    let mut defs: Vec<i16> = Vec::new();
    let mut defs_batch: Vec<i16> = Vec::new();
    let batch = 1 << 20;

    for rg in 0..reader.num_row_groups() {
        let group = reader.get_row_group(rg).expect("row group");
        // One reader per row group: it advances batch by batch across calls.
        let mut cr = group.get_column_reader(idx).expect("column reader");
        loop {
            let mut vals: Vec<i64> = Vec::new();
            defs_batch.clear();
            // read_records returns (records, values, levels); records carry
            // nulls, values do not — `defs_batch` restores row alignment.
            let progress = match (physical, &mut cr) {
                (Physical::INT64, ColumnReader::Int64ColumnReader(c)) => {
                    let (records, values, levels) = c
                        .read_records(batch, Some(&mut defs_batch), None, &mut vals)
                        .expect("read int64 records");
                    i64s.append(&mut vals);
                    (records, values, levels)
                }
                (Physical::INT32, ColumnReader::Int32ColumnReader(c)) => {
                    let mut small = Vec::with_capacity(batch);
                    let (records, values, levels) = c
                        .read_records(batch, Some(&mut defs_batch), None, &mut small)
                        .expect("read int32 records");
                    i64s.extend(small.into_iter().map(i64::from));
                    (records, values, levels)
                }
                (Physical::DOUBLE, ColumnReader::DoubleColumnReader(c)) => {
                    let mut doubles = Vec::with_capacity(batch);
                    let (records, values, levels) = c
                        .read_records(batch, Some(&mut defs_batch), None, &mut doubles)
                        .expect("read double records");
                    f64s.append(&mut doubles);
                    (records, values, levels)
                }
                (other, _) => {
                    panic!("parquet: column {name:?} has unsupported type {other:?}")
                }
            };
            defs.extend_from_slice(&defs_batch);
            if progress == (0, 0, 0) {
                break;
            }
        }
    }
    ColumnValues {
        is_double,
        i64s,
        f64s,
        def_levels: (!defs.is_empty()).then_some(defs),
        max_def: col_descr.max_def_level(),
    }
}

/// Seconds since the epoch: the unit comes from the column's logical
/// timestamp type (ms/µs/ns); without one, the values are already seconds.
fn times_to_seconds(
    reader: &parquet::file::serialized_reader::SerializedFileReader<File>,
    name: &str,
    values: &ColumnValues,
) -> Vec<i64> {
    use parquet::basic::LogicalType;
    use parquet::file::reader::FileReader;
    let descr = reader.metadata().file_metadata().schema_descr();
    let idx = (0..descr.num_columns())
        .find(|&i| descr.column(i).name() == name)
        .expect("column exists");
    let divisor: i64 = match descr.column(idx).logical_type_ref() {
        Some(LogicalType::Timestamp { unit, .. }) => match unit {
            parquet::basic::TimeUnit::MILLIS => 1_000,
            parquet::basic::TimeUnit::MICROS => 1_000_000,
            parquet::basic::TimeUnit::NANOS => 1_000_000_000,
        },
        _ => 1,
    };
    values.i64s.iter().map(|&v| v.div_euclid(divisor)).collect()
}

/// A loaded schema table: the dense-id [`TableData`] boost::pquery trains on
/// plus the raw primary-key value of each dense id.
struct LoadedTable {
    data: TableData,
    raw_keys: Vec<i64>,
}

/// Read every schema table under `<data_dir>/db/<name>.parquet`. Primary keys
/// must be integers (rel-stack's and shop's are); a null primary key or time
/// stops the run; numeric feature nulls become 0.0. Foreign keys resolve in a
/// second pass, after every parent's dense index exists; null or unknown
/// values point at a trailing null-parent slot.
fn load_all(schema: &Schema, data_dir: &Path) -> Vec<LoadedTable> {
    let db_dir = if data_dir.join("db").is_dir() {
        data_dir.join("db")
    } else {
        data_dir.to_path_buf()
    };
    let mut loaded: Vec<LoadedTable> = Vec::with_capacity(schema.tables.len());
    let mut indexes: Vec<HashMap<i64, u32>> = Vec::with_capacity(schema.tables.len());
    // Per-table `edge index -> raw foreign-key values`, kept from the first
    // pass: the parent's dense index may not exist yet.
    let mut raw_fks_per_table: Vec<HashMap<usize, Vec<Option<f64>>>> =
        Vec::with_capacity(schema.tables.len());

    for def in &schema.tables {
        let path = db_dir.join(format!("{}.parquet", def.name));
        let file = File::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let reader = parquet::file::serialized_reader::SerializedFileReader::try_from(file)
            .unwrap_or_else(|e| panic!("parquet {}: {e}", path.display()));

        let raw_key = read_column(&reader, &def.primary_key);
        let mut index: HashMap<i64, u32> = HashMap::with_capacity(raw_key.expanded().len());
        let mut keys = Vec::new();
        let mut raw_keys = Vec::new();
        for (row, v) in raw_key.expanded().into_iter().enumerate() {
            let Some(v) = v else {
                panic!("{}: null primary key at row {row}", path.display())
            };
            let dense = u32::try_from(row).expect("row count fits u32");
            keys.push(dense);
            raw_keys.push(v as i64);
            index.insert(v as i64, dense);
        }

        let times = def.time_column.as_ref().map(|tc| {
            let raw_t = read_column(&reader, tc);
            let seconds = times_to_seconds(&reader, tc, &raw_t);
            let mut out = Vec::with_capacity(keys.len());
            for (row, v) in raw_t.expanded().into_iter().enumerate() {
                if v.is_none() {
                    panic!("{}: null time in {tc} at row {row}", path.display());
                }
                // A null time above panics, so every row's value is present:
                // the non-null values line up with the rows.
                out.push(seconds[row]);
            }
            assert_eq!(out.len(), keys.len(), "{}: time rows ≠ key rows", def.name);
            out
        });

        let mut columns: Vec<Vec<f64>> = Vec::with_capacity(def.columns.len());
        for col in &def.columns {
            let raw_c = read_column(&reader, &col.name);
            let vals: Vec<f64> = raw_c
                .expanded()
                .into_iter()
                .map(|v| v.unwrap_or(0.0))
                .collect();
            assert_eq!(
                vals.len(),
                keys.len(),
                "{}: feature rows ≠ key rows",
                def.name
            );
            columns.push(vals);
        }

        // Foreign keys resolved later: the parent tables may sit later in the
        // schema order. Keep the raw dense-per-row values until then.
        let mut raw_fks: HashMap<usize, Vec<Option<f64>>> = HashMap::new();
        for (ei, edge) in schema.edges.iter().enumerate() {
            if edge.src_table != def.name {
                continue;
            }
            let raw_fk = read_column(&reader, &edge.fkey);
            let vals: Vec<Option<f64>> = raw_fk.expanded();
            assert_eq!(vals.len(), keys.len(), "{}: fkey rows ≠ key rows", def.name);
            raw_fks.insert(ei, vals);
        }

        raw_fks_per_table.push(raw_fks);

        let n_rows = keys.len();
        loaded.push(LoadedTable {
            data: TableData {
                times,
                keys,
                columns,
                fkeys: HashMap::new(),
            },
            raw_keys,
        });
        indexes.push(index);
        println!("ROWS {} {n_rows} {}", def.name, path.display());
    }

    // Second pass: resolve every edge's foreign keys against its parent's
    // dense index. Unknown values point at a trailing null-parent slot, which
    // no entity row occupies (the link store sizes parents to max fk + 1).
    let sentinels: Vec<u32> = loaded
        .iter()
        .map(|l| u32::try_from(l.raw_keys.len()).expect("rows fit u32"))
        .collect();
    for (ti, table) in loaded.iter_mut().enumerate() {
        let raws = &raw_fks_per_table[ti];
        for (ei, edge) in schema.edges.iter().enumerate() {
            let Some(vals) = raws.get(&ei) else {
                continue;
            };
            let dst = schema
                .table_index(&edge.dst_table)
                .unwrap_or_else(|| panic!("schema: edge {ei} references an unknown table"));
            let sentinel = sentinels[dst];
            let index = &indexes[dst];
            let col: Vec<u32> = vals
                .iter()
                .map(|v| {
                    v.and_then(|v| index.get(&(v as i64)).copied())
                        .unwrap_or(sentinel)
                })
                .collect();
            table.data.fkeys.insert(ei, col);
        }
    }
    loaded
}

/// The as-of cut, RelBench's rule: a row is in a table at a timestamp only
/// when the table has no time column or its time is at or before it (the
/// task SQL's `u.CreationDate <= t.timestamp`). Keep the training-table rows
/// whose entity exists at the row's own anchor; an untimed entity table
/// keeps every row.
fn asof_table(tt: TrainingTable, times: Option<&[i64]>) -> TrainingTable {
    let Some(times) = times else {
        return tt;
    };
    let keep: Vec<usize> = (0..tt.n_rows())
        .filter(|&r| {
            let dense = usize::try_from(tt.entities[r]).expect("entity key fits usize");
            times[dense] <= tt.anchors[r]
        })
        .collect();
    if keep.len() == tt.n_rows() {
        return tt;
    }
    // The kept indices ascend, so every column compacts in place — row j is
    // written from row keep[j] (keep[j] >= j, and no position this loop reads
    // was written before) — instead of collecting a second table beside the
    // first: on rel-stack c2-all4 nearly every row is kept, and that second
    // copy of the whole table was where the counted run crossed its ceiling.
    // Values and order are unchanged: the kept rows keep their relative
    // order, the dropped rows are the same rows. The capacity slack beyond
    // the kept rows goes with the columns, released one by one in the
    // binning loop below.
    let mut tt = tt;
    for col in &mut tt.columns {
        for (j, &r) in keep.iter().enumerate() {
            col[j] = col[r];
        }
        col.truncate(keep.len());
    }
    for (j, &r) in keep.iter().enumerate() {
        tt.y[j] = tt.y[r];
        tt.stage[j] = tt.stage[r];
        tt.entities[j] = tt.entities[r];
        tt.anchors[j] = tt.anchors[r];
    }
    let n = keep.len();
    tt.y.truncate(n);
    tt.stage.truncate(n);
    tt.entities.truncate(n);
    tt.anchors.truncate(n);
    tt
}

// ─── Environment readings ───────────────────────────────────────────────────────

fn load1() -> f64 {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|f| f.parse().ok()))
        .unwrap_or(-1.0)
}

fn maxrss_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse().ok()))
        })
        .unwrap_or(0)
}

fn gpu_mib() -> String {
    Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| format!("{} MiB", s.trim().lines().next().unwrap_or("?")))
        .unwrap_or_else(|| "n/a".to_string())
}

fn stage(name: &str, elapsed: std::time::Duration) {
    println!(
        "STAGE {name} {:.3}s maxrss_kb {} load1 {:.2} gpu {}",
        elapsed.as_secs_f64(),
        maxrss_kb(),
        load1(),
        gpu_mib()
    );
}

// ─── record.json (hand-written; no serde) ───────────────────────────────────────

struct RecordStages {
    load: f64,
    train_table: f64,
    search: f64,
    train: f64,
}

fn write_record(
    out_dir: &Path,
    args: &HashMap<String, String>,
    seed: u64,
    stages: &RecordStages,
    extra: &[(&str, String)],
) {
    let mut json =
        String::from("{\n  \"record_version\": 1,\n  \"smoke\": true,\n  \"arm\": \"boost\",\n");
    json.push_str(&format!("  \"dataset\": \"{}\",\n", args["--dataset"]));
    json.push_str(&format!("  \"task\": \"{}\",\n", args["--task"]));
    json.push_str(&format!("  \"seed\": {seed},\n"));
    json.push_str(&format!("  \"schema\": \"{}\",\n", args["--schema"]));
    json.push_str(&format!(
        "  \"stages\": {{\"load\": {:.3}, \"ingest\": null, \"train_table\": {:.3}, \
         \"search\": {:.3}, \"train\": {:.3}}},\n",
        stages.load, stages.train_table, stages.search, stages.train
    ));
    json.push_str(
        "  \"stage_note\": \"ingest is null: the link store build lives inside \
         boost::pquery::training_table, so its time is bundled into train_table\",\n",
    );
    json.push_str(&format!(
        "  \"env\": {{\"maxrss_kb\": {}, \"load1\": {:.2}, \"gpu_used\": \"{}\"}},\n",
        maxrss_kb(),
        load1(),
        gpu_mib()
    ));
    for (key, value) in extra {
        json.push_str(&format!("  \"{key}\": {value},\n"));
    }
    json.push_str(&format!("  \"boost_rev\": \"{}\"\n", git_rev()));
    json.push('}');
    std::fs::write(out_dir.join("record.json"), json).expect("write record.json");
}

fn git_rev() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| {
            String::from_utf8(o.stdout)
                .ok()
                .map(|s| s.trim().to_string())
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

// ─── main ───────────────────────────────────────────────────────────────────────

/// Parse a comma-separated family list into a `FeatureSet`: the named families
/// on, the rest off. An unknown name stops the run — a typoed family would
/// silently shrink the feature set.
fn parse_families(list: &str) -> FeatureSet {
    let mut fs = FeatureSet {
        entity: false,
        child: false,
        child_rows: false,
        age: false,
        recency: false,
        path: false,
    };
    for name in list.split(',') {
        match name.trim() {
            "" => {}
            "entity" => fs.entity = true,
            "child" => fs.child = true,
            "child_rows" => fs.child_rows = true,
            "age" => fs.age = true,
            "recency" => fs.recency = true,
            "path" => fs.path = true,
            other => panic!(
                "unknown feature family {other:?} (valid: entity, child, child_rows, age, recency, path)"
            ),
        }
    }
    fs
}

/// The set's on-families as the canonical comma list, in emission order.
fn families_list(fs: &FeatureSet) -> String {
    [
        ("entity", fs.entity),
        ("child", fs.child),
        ("child_rows", fs.child_rows),
        ("age", fs.age),
        ("recency", fs.recency),
        ("path", fs.path),
    ]
    .iter()
    .filter(|(_, on)| *on)
    .map(|(name, _)| *name)
    .collect::<Vec<&str>>()
    .join(",")
}

fn arg_map() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut it = std::env::args().skip_while(|a| a != "--").skip(1);
    while let (Some(k), Some(v)) = (it.next(), it.next()) {
        map.insert(k, v);
    }
    for required in ["--dataset", "--schema", "--task", "--seed", "--out-dir"] {
        assert!(
            map.contains_key(required),
            "missing required argument {required}"
        );
    }
    map
}

fn main() {
    let args = arg_map();
    let out_dir = PathBuf::from(&args["--out-dir"]);
    std::fs::create_dir_all(&out_dir).expect("out dir");
    let seed: u64 = args["--seed"].parse().expect("--seed integer");
    let (schema, spec, data_dir) = load_schema(Path::new(&args["--schema"]), &args["--task"]);

    println!(
        "ENV dataset={} task={} seed={seed} gpu0 {} load1 {:.2} smoke=true",
        args["--dataset"],
        args["--task"],
        gpu_mib(),
        load1()
    );

    // load: every schema table read here — dense u32 keys, epoch-second times.
    let t = Instant::now();
    let mut loaded = load_all(&schema, &data_dir);
    stage("load", t.elapsed());
    let load_s = t.elapsed().as_secs_f64();

    // The query, parsed against the schema.
    let query = parse(&spec.pql, &schema).expect("the schema pql must parse");

    // The feature families: --families overrides the schema's boost_features key; with
    // neither, the builder's default (entity, child).
    let (families, families_from) = match args.get("--families") {
        Some(list) => (parse_families(list), "--families"),
        None => match &spec.boost_features {
            Some(names) => (parse_families(&names.join(",")), "schema"),
            None => (FeatureSet::default(), "default"),
        },
    };

    // The anchor plan: `count` anchors every `spacing_days`, the last on the
    // validation timestamp; the label horizon is the task's window. The stage
    // fractions come from the actual anchor list, so the last anchor whose
    // window ends at or before the validation timestamp is the last Train
    // anchor, the anchor at val_ts is Valid, any later anchors Test.
    let spacing = spec.anchor_spacing_days * DAY;
    let horizon = spec.window_days * DAY;
    let first = spec.val_ts - (spec.anchor_count - 1) * spacing;
    let last_time: i64 = loaded
        .iter()
        .filter_map(|l| l.data.times.as_ref())
        .flatten()
        .copied()
        .max()
        .unwrap_or_else(|| panic!("no temporal table under {}", data_dir.display()));
    let anchor_times = anchors(
        &AnchorPlan {
            horizon,
            spacing,
            first,
            train_fraction: 0.0,
            valid_fraction: 0.0,
        },
        last_time,
    );
    let i_v = anchor_times
        .iter()
        .position(|&a| a == spec.val_ts)
        .unwrap_or_else(|| {
            panic!(
                "no anchor lands on the validation timestamp: first {first}, \
                 anchors {}..{}",
                anchor_times.first().copied().unwrap_or(0),
                anchor_times.last().copied().unwrap_or(0)
            )
        });
    let span = (anchor_times[anchor_times.len() - 1] - anchor_times[0]) as f64;
    let cut_train = if i_v == 0 {
        0.0
    } else {
        (anchor_times[i_v - 1] - anchor_times[0]) as f64 / span + STAGE_EPS
    };
    let cut_valid = (anchor_times[i_v] - anchor_times[0]) as f64 / span + STAGE_EPS;
    let valid_fraction = if i_v + 1 < anchor_times.len() {
        (cut_valid - cut_train).min(1.0 - cut_train)
    } else {
        1.0 - cut_train
    };
    let plan_a = AnchorPlan {
        horizon,
        spacing,
        first,
        train_fraction: cut_train,
        valid_fraction,
    };
    assert!(
        first >= spec.train_ts,
        "the first anchor {} predates the train timestamp {}",
        first,
        spec.train_ts
    );

    // ingest + train_table: the link store build lives inside training_table.
    let eti = schema
        .table_index(&spec.entity_table)
        .unwrap_or_else(|| panic!("schema: no entity table {}", spec.entity_table));
    let t = Instant::now();
    // The tables move into `Tables`: no second copy of the raw data sits beside
    // the originals while the training table builds. The entity table's times
    // (the as-of cuts read them) are kept beside the moved data; its raw keys
    // come back out for the prediction write.
    let et_times = loaded[eti].data.times.clone();
    let raw_keys = std::mem::take(&mut loaded[eti].raw_keys);
    let tables = Tables {
        tables: loaded.into_iter().map(|l| l.data).collect(),
    };
    let tt_raw = training_table_with(&schema, &tables, &query, &plan_a, &families)
        .expect("the training table must build");
    let n_raw = tt_raw.n_rows();
    let mut tt = asof_table(tt_raw, et_times.as_deref());
    stage("train_table", t.elapsed());
    println!(
        "ASOF_CUT training {}/{} rows kept (entity time at or before its anchor)",
        tt.n_rows(),
        n_raw
    );
    let train_table_s = t.elapsed().as_secs_f64();

    let n_stage = |s: SplitStage| tt.stage.iter().filter(|&&v| v == s).count();
    let n_train = n_stage(SplitStage::Train);
    let n_valid = n_stage(SplitStage::Valid);
    let n_test = n_stage(SplitStage::Test);
    println!(
        "TRAINING_TABLE_ROWS {} (train {n_train} valid {n_valid} test {n_test}) features {}",
        tt.n_rows(),
        tt.feature_names.len()
    );
    println!(
        "FEATURE_SET {} features {} from {families_from}",
        families_list(&families),
        tt.feature_names.len()
    );
    assert!(
        n_train > 0 && n_valid > 0,
        "the anchor plan leaves an empty stage"
    );
    // The last train anchor's window must end at or before the validation
    // timestamp — the assignment's "anchors that end before the validation
    // timestamp".
    if i_v > 0 {
        let last_train = anchor_times[i_v - 1];
        assert!(
            last_train + horizon <= spec.val_ts,
            "a train anchor's window crosses the validation timestamp"
        );
    }

    // The loss follows the query's own target, not a flag.
    let loss = match query.target {
        boost::pquery::Target::Binary(_) => Loss::Logistic,
        boost::pquery::Target::Numeric(_) => Loss::Squared,
    };
    let base_plan = Plan::suggest(loss);
    println!(
        "BASE_PLAN n_bins {} lambda {} alpha {} min_rows_leaf {}",
        base_plan.n_bins, base_plan.lambda, base_plan.alpha, base_plan.min_rows_leaf
    );

    // Quantile edges fit on the train stage only; valid rows and (later) the
    // scoring table's rows read the same cuts.
    let train_idx: Vec<usize> = (0..tt.n_rows())
        .filter(|&i| tt.stage[i] == SplitStage::Train)
        .collect();
    let valid_idx: Vec<usize> = (0..tt.n_rows())
        .filter(|&i| tt.stage[i] == SplitStage::Valid)
        .collect();
    // The raw f64 columns are binned straight into the train and valid vectors,
    // edges fit on the train rows, and each column is released the moment its
    // bins exist — the two-step path's values (bin every row with the same
    // edges, then slice) without the all-rows bin vector or a second copy of
    // the stage rows. The training table's test rows are never binned: the
    // scoring table below reads the same edges. `stage`, `y`, `feature_names`
    // and the row count stay; nothing after this reads the raw columns.
    let (edges, train_bins, valid_bins) =
        binned_train_valid(&mut tt.columns, &train_idx, &valid_idx, base_plan.n_bins);
    let y_train: Vec<f64> = train_idx.iter().map(|&i| tt.y[i]).collect();
    let y_valid: Vec<f64> = valid_idx.iter().map(|&i| tt.y[i]).collect();

    // search: the protocol's space, kumo's "search every list field" move.
    let space = SearchSpace {
        max_depth: vec![4, 6],
        learning_rate: vec![0.05, 0.1],
        lambda: vec![1.0, 10.0],
        n_rounds: vec![300],
    };
    let t = Instant::now();
    let report = plan::search(
        &train_bins,
        &y_train,
        &base_plan,
        &space,
        loss,
        (&valid_bins, &y_valid),
        seed,
    )
    .expect("the search must run");
    stage("search", t.elapsed());
    let search_s = t.elapsed().as_secs_f64();
    println!(
        "SEARCH_TRIALS {} best_score {:.6}",
        report.trials.len(),
        report.best.1
    );

    // train: the best space entry, early stopping at patience 20 on the
    // time-ordered validation stage.
    let t = Instant::now();
    let EarlyStop {
        model,
        best_round,
        best_score,
        rounds_run,
    } = plan::train_with_early_stopping(
        &train_bins,
        &y_train,
        &report.best.0,
        loss,
        (&valid_bins, &y_valid),
        20,
    )
    .expect("the final training must run");
    stage("train", t.elapsed());
    let train_s = t.elapsed().as_secs_f64();
    println!(
        "EARLY_STOP best_round {best_round} best_score {best_score:.6} rounds_run {rounds_run}"
    );

    // The final model on the validation rows, outside the protocol's timed
    // stages: roc_auc for a binary target, nmae — mean absolute error over the
    // training labels' standard deviation (ddof 1) — for a numeric one.
    let valid_pred: Vec<f64> = (0..valid_idx.len())
        .map(|p| {
            let bins: Vec<u32> = valid_bins.iter().map(|c| c[p]).collect();
            match loss {
                Loss::Logistic => model.predict_proba_row(&bins),
                Loss::Squared => model.predict_row(&bins),
            }
        })
        .collect();
    let (valid_metric, valid_value) = match loss {
        Loss::Logistic => ("roc_auc", roc_auc(&valid_pred, &y_valid)),
        Loss::Squared => ("nmae", nmae(&valid_pred, &y_valid, &y_train)),
    };
    println!("VALID_METRIC {valid_metric} {valid_value:.6} rows {n_valid}");

    // score (untimed, outside the protocol's boundary): the entities that
    // exist at the test timestamp (the as-of cut keeps them — the same rule
    // as above), features through the same training_table machinery, labels
    // ignored — the pinned task files hold the truth. The scoring table's
    // feature columns come in the same order as the training table's, so the
    // training edges bin them. The spacing puts the next anchor past the
    // last event, so the scoring table holds the test anchor only.
    let t = Instant::now();
    let score_spacing = (last_time - spec.test_ts).saturating_add(DAY);
    let score_plan = AnchorPlan {
        horizon: 0,
        spacing: score_spacing,
        first: spec.test_ts,
        train_fraction: 0.0,
        valid_fraction: 0.0,
    };
    let score_tt = training_table_with(&schema, &tables, &query, &score_plan, &families)
        .expect("the scoring table must build");
    let n_raw = score_tt.n_rows();
    let score_tt = asof_table(score_tt, et_times.as_deref());
    println!(
        "ASOF_CUT scoring {}/{} rows kept (entity time at or before the test anchor)",
        score_tt.n_rows(),
        n_raw
    );
    assert_eq!(
        score_tt.columns.len(),
        edges.len(),
        "scoring features align with training"
    );
    let mut predictions: Vec<(i64, i64, f64)> = Vec::with_capacity(score_tt.n_rows());
    for r in 0..score_tt.n_rows() {
        let mut bins = Vec::with_capacity(score_tt.columns.len());
        for (f, col) in score_tt.columns.iter().enumerate() {
            bins.push(apply_quantile_edges(&[col[r]], &edges[f])[0]);
        }
        let prediction = match loss {
            Loss::Logistic => model.predict_proba_row(&bins),
            Loss::Squared => model.predict_row(&bins),
        };
        let dense = usize::try_from(score_tt.entities[r]).expect("entity key fits usize");
        predictions.push((raw_keys[dense], spec.test_ts, prediction));
    }
    let score_s = t.elapsed();
    println!(
        "SCORE (untimed) {:.3}s maxrss_kb {} load1 {:.2} gpu {}",
        score_s.as_secs_f64(),
        maxrss_kb(),
        load1(),
        gpu_mib()
    );
    println!("PREDICTION_ROWS {}", predictions.len());

    // predictions.parquet + record.json.
    let pred_path = out_dir.join("predictions.parquet");
    write_predictions(&pred_path, &predictions);
    write_record(
        &out_dir,
        &args,
        seed,
        &RecordStages {
            load: load_s,
            train_table: train_table_s,
            search: search_s,
            train: train_s,
        },
        &[
            ("training_table_rows", format!("{}", tt.n_rows())),
            ("train_rows", format!("{n_train}")),
            ("valid_rows", format!("{n_valid}")),
            ("test_stage_rows", format!("{n_test}")),
            ("search_trials", format!("{}", report.trials.len())),
            ("search_best_score", format!("{:.6}", report.best.1)),
            (
                "early_stop",
                format!(
                    "{{\"best_round\": {best_round}, \"best_score\": {best_score:.6}, \"rounds_run\": {rounds_run}}}"
                ),
            ),
            ("valid_metric", format!("\"{valid_metric}\"")),
            ("valid_value", format!("{valid_value:.6}")),
            ("valid_rows", format!("{n_valid}")),
            ("families", format!("\"{}\"", families_list(&families))),
            ("families_from", format!("\"{families_from}\"")),
            ("prediction_rows", format!("{}", predictions.len())),
            ("predictions", format!("\"{}\"", pred_path.display())),
        ],
    );
    println!("RECORD {}", out_dir.join("record.json").display());
    println!("ARM_DONE");
}

/// Rank-based ROC AUC over the validation rows: ties take the average rank, the
/// positives' rank sum feeds the Mann-Whitney U. NaN when one class is absent —
/// there is no ordering to measure.
fn roc_auc(scores: &[f64], labels: &[f64]) -> f64 {
    let n_pos = labels.iter().filter(|&&y| y > 0.0).count();
    let n_neg = labels.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).expect("scores are not NaN"));
    let mut rank = vec![0.0; scores.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let avg = (i + j + 2) as f64 / 2.0; // the average of the 1-based ranks i+1..=j+1
        for &k in &order[i..=j] {
            rank[k] = avg;
        }
        i = j + 1;
    }
    let rank_sum: f64 = (0..labels.len())
        .filter(|&k| labels[k] > 0.0)
        .map(|k| rank[k])
        .sum();
    (rank_sum - (n_pos * (n_pos + 1)) as f64 / 2.0) / (n_pos * n_neg) as f64
}

/// Mean absolute error over the training labels' standard deviation (ddof 1);
/// NaN when fewer than two training labels give no standard deviation.
fn nmae(pred: &[f64], truth: &[f64], train: &[f64]) -> f64 {
    if train.len() < 2 {
        return f64::NAN;
    }
    let mean = train.iter().sum::<f64>() / train.len() as f64;
    let var = train
        .iter()
        .map(|y| (y - mean) * (y - mean))
        .sum::<f64>()
        / (train.len() - 1) as f64;
    let mae = pred
        .iter()
        .zip(truth)
        .map(|(p, y)| (p - y).abs())
        .sum::<f64>()
        / pred.len() as f64;
    mae / var.sqrt()
}

/// Write the predictions as a three-column parquet file, no compression.
fn write_predictions(path: &Path, rows: &[(i64, i64, f64)]) {
    use parquet::basic::Type as Physical;
    use parquet::data_type::{DoubleType, Int64Type};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::types::Type;

    let fields = vec![
        Arc::new(
            Type::primitive_type_builder("entity", Physical::INT64)
                .with_repetition(parquet::basic::Repetition::REQUIRED)
                .build()
                .expect("type"),
        ),
        Arc::new(
            Type::primitive_type_builder("anchor_time", Physical::INT64)
                .with_repetition(parquet::basic::Repetition::REQUIRED)
                .build()
                .expect("type"),
        ),
        Arc::new(
            Type::primitive_type_builder("prediction", Physical::DOUBLE)
                .with_repetition(parquet::basic::Repetition::REQUIRED)
                .build()
                .expect("type"),
        ),
    ];
    let schema = Arc::new(
        Type::group_type_builder("schema")
            .with_fields(fields)
            .build()
            .expect("schema"),
    );
    let file = File::create(path).expect("predictions file");
    let props = Arc::new(WriterProperties::builder().build());
    let mut writer = SerializedFileWriter::new(file, schema, props).expect("parquet writer");
    {
        let mut rg = writer.next_row_group().expect("row group");
        let mut column = rg.next_column().expect("next column").expect("column 0");
        let entities: Vec<i64> = rows.iter().map(|r| r.0).collect();
        column
            .typed::<Int64Type>()
            .write_batch(&entities, None, None)
            .expect("write entity");
        column.close().expect("close entity");
        let mut column = rg.next_column().expect("next column").expect("column 1");
        let anchors_col: Vec<i64> = rows.iter().map(|r| r.1).collect();
        column
            .typed::<Int64Type>()
            .write_batch(&anchors_col, None, None)
            .expect("write anchor_time");
        column.close().expect("close anchor_time");
        let mut column = rg.next_column().expect("next column").expect("column 2");
        let predictions: Vec<f64> = rows.iter().map(|r| r.2).collect();
        column
            .typed::<DoubleType>()
            .write_batch(&predictions, None, None)
            .expect("write prediction");
        column.close().expect("close prediction");
        rg.close().expect("close row group");
    }
    writer.close().expect("close writer");
}
