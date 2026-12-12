//! The kumo shop demo: one PQL sentence in, one labelled training table out, one `train_gbm`
//! fit on its train stage.
//!
//! The sentence is kumo-engine's own example,
//! `PREDICT COUNT(orders.*, 0, 30, days) > 0 FOR EACH customers.customer_id WHERE
//! COUNT(orders.*, -90, 0, days) > 0`, parsed against a shop-shaped [`Schema`] built in code.
//! The dataset is seeded and synthetic: two customer populations, one ordering often and
//! largely, one rarely and small, so the backward-window features carry the forward label.
//! The example prints the table's shape, its split sizes, the first three rows with feature
//! names, then quantile-bins the features (edges fit on the train stage only), fits
//! [`train_gbm`] under [`Loss::Logistic`], and prints the training log-loss.
//!
//! Run: `cargo run --example pql`.

use std::collections::HashMap;

use boost::pquery::{
    AnchorPlan, ColumnDef, ColumnKind, EdgeDef, Schema, SplitStage, TableData, TableDef, Tables,
    parse, training_table,
};
use boost::{Loss, apply_quantile_edges, fit_quantile_edges, train_gbm};

const DAY: i64 = 86_400;

/// xorshift64*, seeded deterministically; no dependency.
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

fn main() {
    // The kumo shop: customers <- orders (orders.customer_id references customers.customer_id).
    // `channel` is categorical: named by the schema, carried by no data, not a feature here.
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
        ],
        edges: vec![EdgeDef {
            src_table: "orders".to_string(),
            fkey: "customer_id".to_string(),
            dst_table: "customers".to_string(),
        }],
    };

    // Seeded synthetic data. Every third customer is a heavy buyer (many large orders); the
    // rest buy rarely and small. Age marks the population, so the backward-window features
    // and the entity column both carry the forward label.
    let mut rng = Rng::new(20261207);
    let n_customers = 60usize;
    let span_days = 400i64;

    let mut customers = TableData {
        times: Some(Vec::new()),
        keys: Vec::new(),
        columns: vec![Vec::new()],
        fkeys: HashMap::new(),
    };
    for c in 0..n_customers {
        let heavy = c % 3 == 0;
        customers
            .times
            .as_mut()
            .expect("customers have times")
            .push(0); // everyone signed up before the history starts
        customers.keys.push(c as u32);
        customers.columns[0].push(if heavy {
            55.0 + rng.below(15) as f64
        } else {
            20.0 + rng.below(25) as f64
        });
    }

    let mut orders = TableData {
        times: Some(Vec::new()),
        keys: Vec::new(),
        columns: vec![Vec::new()],
        fkeys: HashMap::new(),
    };
    for c in 0..n_customers {
        let heavy = c % 3 == 0;
        let n_orders = if heavy { 20 } else { 4 };
        for _ in 0..n_orders {
            orders
                .times
                .as_mut()
                .expect("orders have times")
                .push(rng.below(span_days as u64) as i64 * DAY);
            orders.keys.push(orders.keys.len() as u32);
            orders.columns[0].push(if heavy {
                60.0 + rng.below(80) as f64
            } else {
                5.0 + rng.below(30) as f64
            });
            orders.fkeys.entry(0usize).or_default().push(c as u32);
        }
    }

    // The kumo sentence: will this customer order again in the next 30 days, asked only of
    // customers who ordered in the past 90?
    let q = parse(
        "PREDICT COUNT(orders.*, 0, 30, days) > 0 \
         FOR EACH customers.customer_id \
         WHERE COUNT(orders.*, -90, 0, days) > 0",
        &schema,
    )
    .expect("the kumo sentence must parse against the shop schema");

    let plan = AnchorPlan {
        horizon: 30 * DAY,
        spacing: 5 * DAY,
        first: 0,
        train_fraction: 0.7,
        valid_fraction: 0.15,
    };
    let tables = Tables {
        tables: vec![customers, orders],
    };
    let tt = training_table(&schema, &tables, &q, &plan).expect("the training table must build");

    let n_stage = |s: SplitStage| tt.stage.iter().filter(|&&v| v == s).count();
    println!("features: {}", tt.feature_names.len());
    println!(
        "rows: {} (train {}, valid {}, test {})",
        tt.n_rows(),
        n_stage(SplitStage::Train),
        n_stage(SplitStage::Valid),
        n_stage(SplitStage::Test)
    );
    println!(
        "first feature: `{}`; last: `{}`",
        tt.feature_names[0],
        tt.feature_names[tt.feature_names.len() - 1]
    );
    println!("first three rows:");
    for i in 0..3.min(tt.n_rows()) {
        println!(
            "  entity {} @ day {}  y = {}",
            tt.entities[i],
            tt.anchors[i] / DAY,
            tt.y[i]
        );
        for (j, name) in tt.feature_names.iter().enumerate() {
            println!("    {name:<28} = {:>8.2}", tt.columns[j][i]);
        }
    }

    // Quantile edges fit on the train stage only (no peeking at valid/test), then the train
    // rows binned with them.
    let train_idx: Vec<usize> = (0..tt.n_rows())
        .filter(|&i| tt.stage[i] == SplitStage::Train)
        .collect();
    assert!(
        !train_idx.is_empty(),
        "the anchor plan leaves an empty train stage"
    );
    let y_train: Vec<f64> = train_idx.iter().map(|&i| tt.y[i]).collect();
    let n_bins = 16u32;
    let mut feature_bins: Vec<Vec<u32>> = Vec::with_capacity(tt.columns.len());
    for col in &tt.columns {
        let train_col: Vec<f64> = train_idx.iter().map(|&i| col[i]).collect();
        let edges = fit_quantile_edges(&train_col, n_bins);
        feature_bins.push(apply_quantile_edges(&train_col, &edges));
    }

    let model = train_gbm(
        &feature_bins,
        &y_train,
        n_bins,
        1.0, // lambda
        0.0, // alpha
        4,   // max_depth
        8,   // min_rows_leaf
        60,  // n_rounds
        0.3, // learning_rate
        Loss::Logistic,
    );

    // Training log-loss: the fit diagnostic on the rows the model saw.
    let eps = 1e-6;
    let mut log_loss = 0.0;
    for r in 0..train_idx.len() {
        let row_bins: Vec<u32> = feature_bins.iter().map(|col| col[r]).collect();
        let p = model.predict_proba_row(&row_bins).clamp(eps, 1.0 - eps);
        let y = y_train[r];
        log_loss -= y * p.ln() + (1.0 - y) * (1.0 - p).ln();
    }
    log_loss /= train_idx.len() as f64;
    println!(
        "train log-loss: {:.4} over {} train rows (60 rounds, depth 4, lr 0.3)",
        log_loss,
        train_idx.len()
    );
}
