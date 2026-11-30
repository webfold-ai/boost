//! Real resource measurement via the Lloyd codebook (boost::quant::fit, Song.BoostKernel's
//! δS=0 fixed point) — NOT bf16, NOT tern3. Logic ported verbatim from lorelake::checkpoint
//! (parse_header/read_values/compress_tensor/the hand-rolled safetensors-header JSON reader);
//! copied rather than depended-on so this avoids lorelake's iotadb->bedrock dependency chain,
//! which this box doesn't have synced. Handles both single-file and sharded (index.json) models.
//!
//!   cargo run --release --example lloyd_resource_bench -- <model_dir> [k]
use boost::quant::{assign, fit};
// (crate is boost itself here, not an external dep)
use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
enum Json { Object(Vec<(String, Json)>), Array(Vec<Json>), String(String), Number(f64) }

struct JsonParser<'a> { s: &'a [u8], i: usize }
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self { JsonParser { s: s.as_bytes(), i: 0 } }
    fn skip_ws(&mut self) { while self.i < self.s.len() && (self.s[self.i] as char).is_whitespace() { self.i += 1; } }
    fn peek(&self) -> Option<u8> { self.s.get(self.i).copied() }
    fn parse_value(&mut self) -> Json {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Json::String(self.parse_string()),
            _ => Json::Number(self.parse_number()),
        }
    }
    fn parse_object(&mut self) -> Json {
        self.i += 1;
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b'}') { self.i += 1; break; }
            if self.peek() == Some(b',') { self.i += 1; continue; }
            self.skip_ws();
            let key = self.parse_string();
            self.skip_ws();
            self.i += 1;
            let val = self.parse_value();
            entries.push((key, val));
        }
        Json::Object(entries)
    }
    fn parse_array(&mut self) -> Json {
        self.i += 1;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(b']') { self.i += 1; break; }
            if self.peek() == Some(b',') { self.i += 1; continue; }
            items.push(self.parse_value());
        }
        Json::Array(items)
    }
    fn parse_string(&mut self) -> String {
        self.i += 1;
        let mut out = String::new();
        loop {
            match self.s[self.i] {
                b'"' => { self.i += 1; break; }
                b'\\' => { self.i += 1; out.push(self.s[self.i] as char); self.i += 1; }
                c => { out.push(c as char); self.i += 1; }
            }
        }
        out
    }
    fn parse_number(&mut self) -> f64 {
        let start = self.i;
        while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { self.i += 1; }
        std::str::from_utf8(&self.s[start..self.i]).unwrap().parse().unwrap_or(0.0)
    }
}
impl Json {
    fn as_object(&self) -> &[(String, Json)] { match self { Json::Object(o) => o, _ => &[] } }
    fn field(&self, key: &str) -> Option<&Json> { self.as_object().iter().find(|(k, _)| k == key).map(|(_, v)| v) }
    fn as_string(&self) -> String { match self { Json::String(s) => s.clone(), _ => String::new() } }
    fn as_usize_vec(&self) -> Vec<usize> {
        match self {
            Json::Array(a) => a.iter().map(|v| match v { Json::Number(n) => *n as usize, _ => 0 }).collect(),
            _ => vec![],
        }
    }
}

struct TensorMeta { name: String, dtype: String, shape: Vec<usize>, start: usize, end: usize }

fn parse_header(bytes: &[u8]) -> (Vec<TensorMeta>, usize) {
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let hdr_str = std::str::from_utf8(&bytes[8..8 + hlen]).expect("safetensors header utf8");
    let data_start = 8 + hlen;
    let root = JsonParser::new(hdr_str).parse_value();
    let metas = root.as_object().iter()
        .filter(|(name, _)| name != "__metadata__")
        .filter_map(|(name, entry)| {
            let offsets = entry.field("data_offsets")?.as_usize_vec();
            Some(TensorMeta {
                name: name.clone(),
                dtype: entry.field("dtype")?.as_string(),
                shape: entry.field("shape")?.as_usize_vec(),
                start: *offsets.first()?,
                end: *offsets.get(1)?,
            })
        }).collect();
    (metas, data_start)
}

fn bf16_to_f64(bits: u16) -> f64 { f32::from_bits(u32::from(bits) << 16).into() }
fn f16_to_f64(bits: u16) -> f64 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    let bits32 = if exp == 0 {
        if frac == 0 { sign } else {
            let (mut e, mut f) = (-14i32, frac);
            while f & 0x400 == 0 { f <<= 1; e -= 1; }
            f &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1F { sign | 0xFF00_0000 | (frac << 13) }
    else { sign | ((exp + 112) << 23) | (frac << 13) };
    f32::from_bits(bits32).into()
}

fn read_values(data: &[u8], meta: &TensorMeta) -> Vec<f64> {
    let raw = &data[meta.start..meta.end];
    match meta.dtype.as_str() {
        "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()).into()).collect(),
        "F16" => raw.chunks_exact(2).map(|c| f16_to_f64(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
        "BF16" => raw.chunks_exact(2).map(|c| bf16_to_f64(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
        other => panic!("unsupported dtype {other} for {}", meta.name),
    }
}

/// One tensor's Lloyd-codebook cost: k f64 levels (shared) + 1 byte index per weight (k<=256).
fn compressed_bytes(vals: &[f64], k: usize) -> usize {
    let cb = fit(vals, k, 12, i32::try_from(k).unwrap_or(255) - 1);
    let _idx: Vec<u8> = vals.iter().map(|&x| assign(x, &cb.levels) as u8).collect();
    cb.levels.len() * 8 + vals.len() // levels (f64) + one u8 index per weight
}

fn model_files(dir: &str) -> Vec<String> {
    let single = format!("{dir}/model.safetensors");
    if std::path::Path::new(&single).exists() {
        return vec![single];
    }
    let idx = std::fs::read_to_string(format!("{dir}/model.safetensors.index.json")).expect("index.json");
    let root = JsonParser::new(&idx).parse_value();
    let wm = root.field("weight_map").expect("weight_map");
    let mut files: Vec<String> = wm.as_object().iter().map(|(_, v)| v.as_string()).collect();
    files.sort();
    files.dedup();
    files.into_iter().map(|f| format!("{dir}/{f}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).expect("usage: lloyd_resource_bench <model_dir> [k]");
    let k: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(16);
    let files = model_files(dir);
    let t0 = Instant::now();
    let (mut raw_bytes, mut compressed, mut n_tensors, mut n_params) = (0u64, 0u64, 0usize, 0u64);
    for f in &files {
        let bytes = std::fs::read(f).unwrap_or_else(|e| panic!("read {f}: {e}"));
        let (metas, data0) = parse_header(&bytes);
        let data = &bytes[data0..];
        for meta in &metas {
            let vals = read_values(data, meta);
            let numel = vals.len() as u64;
            raw_bytes += (meta.end - meta.start) as u64;
            compressed += compressed_bytes(&vals, k) as u64;
            n_params += numel;
            n_tensors += 1;
        }
        eprintln!("  {f}: {n_tensors} tensors so far, {:.1}s elapsed", t0.elapsed().as_secs_f64());
    }
    println!("model: {dir}");
    println!("k (codebook levels): {k}");
    println!("tensors: {n_tensors}   params: {n_params} ({:.2}B)", n_params as f64 / 1e9);
    println!("raw bytes (source dtype): {raw_bytes} ({:.2} GB)", raw_bytes as f64 / 1e9);
    println!("Lloyd-compressed bytes:   {compressed} ({:.2} GB)", compressed as f64 / 1e9);
    println!("ratio (raw/compressed): {:.3}", raw_bytes as f64 / compressed as f64);
    println!("bits/weight (indices only, excl. shared levels table): {:.2}", 8.0);
    println!("effective bits/weight (compressed/params): {:.3}", compressed as f64 * 8.0 / n_params as f64);
    println!("wall time: {:.1}s", t0.elapsed().as_secs_f64());
}
