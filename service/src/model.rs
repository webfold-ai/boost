use serde::Deserialize;
use serde_json::{Value,json};
use boost::{GbmModel,Loss,MISSING_BIN,train_gbm};
pub const NAME:&str="boost-api";
pub const PATH:&str="/v1/predict";
pub const INPUT:&str="rows of pre-binned features, null means missing; startup data has rows, targets, n_bins and task";
#[derive(Clone,Copy,Deserialize)]
#[serde(rename_all="lowercase")]
enum Task{Regression,Binary}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Dataset{rows:Vec<Vec<Option<u32>>>,targets:Vec<f64>,n_bins:u32,task:Task}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query{rows:Vec<Vec<Option<u32>>>}
pub struct Model{model:GbmModel,width:usize,n_bins:u32,task:Task}
fn bins(row:&[Option<u32>],width:usize,n_bins:u32)->Result<Vec<u32>,&'static str>{
 if row.len()!=width{return Err("feature_width");}
 row.iter().map(|v|match v{None=>Ok(MISSING_BIN),Some(n) if *n<n_bins=>Ok(*n),_=>Err("bin_range")}).collect()
}
impl Model{
 pub fn fit(bytes:&[u8])->Result<Self,&'static str>{
  let d:Dataset=serde_json::from_slice(bytes).map_err(|_|"invalid_operator_dataset")?;
  let n=d.rows.len();let width=d.rows.first().map(Vec::len).unwrap_or(0);
  if !(16..=1024).contains(&n)||!(1..=32).contains(&width)||!(2..=64).contains(&d.n_bins)||d.targets.len()!=n{return Err("dataset_bound");}
  if d.targets.iter().any(|v|!v.is_finite()||v.abs()>1e6){return Err("target_range");}
  let loss=match d.task{
   Task::Regression=>Loss::Squared,
   Task::Binary=>{
    if d.targets.iter().any(|v|*v!=0.0&&*v!=1.0)||!d.targets.contains(&0.0)||!d.targets.contains(&1.0){return Err("binary_labels");}
    Loss::Logistic
   }
  };
  let mut columns=vec![Vec::with_capacity(n);width];
  for row in &d.rows{for (i,b) in bins(row,width,d.n_bins)?.into_iter().enumerate(){columns[i].push(b);}}
  let model=train_gbm(&columns,&d.targets,d.n_bins,1.0,0.0,3,2,32,0.1,loss);
  Ok(Self{model,width,n_bins:d.n_bins,task:d.task})
 }
 pub fn invoke(&self,bytes:&[u8])->Result<Value,&'static str>{
  let q:Query=serde_json::from_slice(bytes).map_err(|_|"invalid_query")?;
  if q.rows.is_empty()||q.rows.len()>128{return Err("row_bound");}
  let mut results=Vec::with_capacity(q.rows.len());
  for row in q.rows{
   let b=bins(&row,self.width,self.n_bins)?;
   let v=self.model.predict_proba_row(&b);
   if !v.is_finite(){return Err("nonfinite_prediction");}
   results.push(v);
  }
  Ok(json!({"task":match self.task{Task::Regression=>"regression",Task::Binary=>"binary"},"predictions":results,"value_kind":match self.task{Task::Regression=>"raw_regression",Task::Binary=>"model_probability"},"external_calibration":false,"feature_width":self.width,"n_bins":self.n_bins}))
 }
}
#[cfg(test)] pub const QUERY:&str=r#"{"rows":[[0],[3],[null]]}"#;
#[cfg(test)] pub const FIXTURE:&str=r#"{"rows":[[0],[0],[0],[0],[1],[1],[1],[1],[2],[2],[2],[2],[3],[3],[3],[3]],"targets":[0,0,0,0,1,1,1,1,5,5,5,5,10,10,10,10],"n_bins":4,"task":"regression"}"#;
#[cfg(test)] mod tests{use super::*;#[test]fn trained_gbm_real_predictions(){let m=Model::fit(FIXTURE.as_bytes()).unwrap();let r=m.invoke(QUERY.as_bytes()).unwrap();let v=r["predictions"].as_array().unwrap();assert!(v[0].as_f64().unwrap()<v[1].as_f64().unwrap());assert!(v[2].as_f64().unwrap().is_finite());assert!(m.invoke(br#"{"rows":[[4]]}"#).is_err());assert!(m.invoke(br#"{"rows":[[0,1]]}"#).is_err());assert!(Model::fit(b"{}").is_err());}}
