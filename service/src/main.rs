//! Native owner-only advisory service. No request can fit or load a model.
mod model;
use axum::{body::to_bytes,extract::{Request,State},http::{header,HeaderValue,Method,StatusCode},response::{IntoResponse,Response},Router};
use serde_json::{Value,json};
use std::{sync::Arc,time::Duration,io::Read};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
const MAX_BODY:usize=64*1024;
const MAX_MODEL:usize=1024*1024;
#[derive(Clone)]
struct Service { token:Arc<str>, model:Arc<model::Model>, digest:Arc<str>, slot:Arc<Semaphore> }
fn response(code:StatusCode, data:Value)->Response {
 let mut r=(code,data.to_string()).into_response();
 let h=r.headers_mut();
 h.insert(header::CONTENT_TYPE,HeaderValue::from_static("application/json"));
 h.insert(header::CACHE_CONTROL,HeaderValue::from_static("no-store"));
 h.insert("x-content-type-options",HeaderValue::from_static("nosniff"));
 if code==StatusCode::UNAUTHORIZED {h.insert(header::WWW_AUTHENTICATE,HeaderValue::from_static("Bearer"));}
 r
}
fn err(code:StatusCode,kind:&str)->Response {response(code,json!({"error":kind}))}
fn valid_token(s:&str)->bool {s.len()==64 && s.bytes().all(|b|b.is_ascii_digit()||(b'a'..=b'f').contains(&b))}
fn authenticate(secret:&str, presented:&str)->bool {
 let Some(token)=presented.strip_prefix("Bearer ") else{return false};
 valid_token(token) && valid_token(secret) && bool::from(token.as_bytes().ct_eq(secret.as_bytes()))
}
fn read_file(path:&str,max:usize)->std::io::Result<Vec<u8>> {
 let mut input=Vec::new(); let file=std::fs::File::open(path)?;
 if !file.metadata()?.is_file(){return Err(std::io::Error::other("regular file required"));}
 file.take(max as u64+1).read_to_end(&mut input)?;
 if input.len()>max || input.is_empty(){return Err(std::io::Error::other("file bound"));}
 Ok(input)
}
fn make_service(token:String, bytes:&[u8])->Result<Service,&'static str>{
 if !valid_token(&token){return Err("invalid token file");}
 if bytes.is_empty()||bytes.len()>MAX_MODEL{return Err("model input bound");}
 let model=model::Model::fit(bytes)?;
 let digest=apeiron::map::hashtrinity::crypto::sha256(bytes).iter().map(|b|format!("{b:02x}")).collect::<String>();
 Ok(Service{token:Arc::from(token),model:Arc::new(model),digest:Arc::from(digest),slot:Arc::new(Semaphore::new(1))})
}
async fn handle(State(s):State<Service>, req:Request)->Response{
 let path=req.uri().path().to_owned();
 if req.uri().query().is_some(){return err(StatusCode::NOT_FOUND,"not_found");}
 if req.headers().contains_key(header::ORIGIN){return err(StatusCode::FORBIDDEN,"origin_refused");}
 if req.method()==Method::GET && path=="/health"{return response(StatusCode::OK,json!({"ok":true,"service":model::NAME}));}
 if req.method()==Method::GET && path=="/contract.json"{return response(StatusCode::OK,json!({"version":1,"operation":model::PATH,"input":model::INPUT,"authentication":"operator bearer 64 lowercase hex","model_source":"bounded operator data fitted once at startup","advisory_only":true,"retained":false,"max_body_bytes":MAX_BODY,"hosted_webfold_auth":false}));}
 if req.method()!=Method::POST||path!=model::PATH{return err(StatusCode::NOT_FOUND,"not_found");}
 let mut auth=req.headers().get_all(header::AUTHORIZATION).iter();
 let Some(v)=auth.next()else{return err(StatusCode::UNAUTHORIZED,"unauthenticated");};
 if auth.next().is_some()||!authenticate(&s.token,v.to_str().unwrap_or("")){return err(StatusCode::UNAUTHORIZED,"unauthenticated");}
 let mut ct=req.headers().get_all(header::CONTENT_TYPE).iter();
 let valid=ct.next().and_then(|v|v.to_str().ok()).is_some_and(|v|matches!(v,"application/json"|"application/json; charset=utf-8"));
 if !valid||ct.next().is_some()||req.headers().contains_key(header::CONTENT_ENCODING){return err(StatusCode::BAD_REQUEST,"invalid_body");}
 let Ok(slot)=s.slot.try_acquire_owned()else{return err(StatusCode::TOO_MANY_REQUESTS,"busy");};
 let bytes=match tokio::time::timeout(Duration::from_secs(5),to_bytes(req.into_body(),MAX_BODY)).await {
  Ok(Ok(b)) if !b.is_empty()=>b, Ok(Ok(_))=>return err(StatusCode::BAD_REQUEST,"invalid_body"),
  Ok(Err(_))=>return err(StatusCode::PAYLOAD_TOO_LARGE,"body_limit"), Err(_)=>return err(StatusCode::REQUEST_TIMEOUT,"body_timeout")
 };
 let model=s.model.clone(); let digest=s.digest.clone();
 match tokio::task::spawn_blocking(move||{let _slot=slot;model.invoke(&bytes)}).await{
  Ok(Ok(data))=>response(StatusCode::OK,json!({"advisory_only":true,"operator_data_sha256":digest.as_ref(),"result":data})),
  Ok(Err(kind))=>err(StatusCode::BAD_REQUEST,kind),Err(_)=>err(StatusCode::SERVICE_UNAVAILABLE,"unavailable"),
 }
}
fn app(s:Service)->Router {Router::new().fallback(handle).with_state(s)}
#[tokio::main(flavor="current_thread")]
async fn main()->Result<(),Box<dyn std::error::Error>> {
 let token=String::from_utf8(read_file(&std::env::var("WEBFOLD_SERVICE_TOKEN_FILE")?,64)?)?;
 let bytes=read_file(&std::env::var("WEBFOLD_SERVICE_MODEL_FILE")?,MAX_MODEL)?;
 let state=make_service(token,&bytes).map_err(std::io::Error::other)?;
 let addr:std::net::SocketAddr=std::env::var("WEBFOLD_SERVICE_LISTEN").unwrap_or_else(|_|"127.0.0.1:8787".into()).parse()?;
 if !addr.ip().is_loopback()&&std::env::var("WEBFOLD_SERVICE_PRIVATE_NETWORK").ok().as_deref()!=Some("1"){return Err("non-loopback requires explicit private-network opt-in".into());}
 axum::serve(tokio::net::TcpListener::bind(addr).await?,app(state)).await?; Ok(())
}
#[cfg(test)]
mod tests {
 use super::*; use axum::body::Body; use tower::ServiceExt;
 #[test] fn actual_native_router(){
  tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async{
   let secret="0123456789abcdef".repeat(4); let s=make_service(secret.clone(),model::FIXTURE.as_bytes()).unwrap();
   let call=|auth:Option<&str>,body:&'static str|{
    let mut b=axum::http::Request::builder().method("POST").uri(model::PATH).header("content-type","application/json");
    if let Some(v)=auth{b=b.header("authorization",v);} b.body(Body::from(body)).unwrap()
   };
   let bearer=format!("Bearer {secret}");
   let r=app(s.clone()).oneshot(call(None,model::QUERY)).await.unwrap(); assert_eq!(r.status(),401);
   let r=app(s.clone()).oneshot(call(Some("Bearer wrong"),model::QUERY)).await.unwrap(); assert_eq!(r.status(),401);
   let mut dup=call(Some(&bearer),model::QUERY);dup.headers_mut().append(header::AUTHORIZATION,HeaderValue::from_static("Bearer duplicate"));
   assert_eq!(app(s.clone()).oneshot(dup).await.unwrap().status(),401);
   let r=app(s.clone()).oneshot(call(Some(&bearer),"{}")).await.unwrap(); assert_eq!(r.status(),400);
   let r=app(s.clone()).oneshot(call(Some(&bearer),model::QUERY)).await.unwrap(); assert_eq!(r.status(),200);
   let bytes=to_bytes(r.into_body(),MAX_BODY).await.unwrap();let data:Value=serde_json::from_slice(&bytes).unwrap();
   assert_eq!(data["advisory_only"],true);assert_eq!(data["operator_data_sha256"],s.digest.as_ref());
   let expected=json!({"advisory_only":true,"operator_data_sha256":s.digest.as_ref(),"result":s.model.invoke(model::QUERY.as_bytes()).unwrap()}).to_string();
   assert_eq!(bytes.as_ref(),expected.as_bytes());
   assert!(make_service("bad".into(),model::FIXTURE.as_bytes()).is_err());
  })
 }
}
