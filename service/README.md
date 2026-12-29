# boost owner-local native service

Actual API on the existing native engine. actual startup gradient-boosted regression or binary training; input pre-binned rows 16..1024, 1..32 features, n_bins2..64, explicit null missing values, targets finite, binary labels 0/1 both present. Fixed 32 rounds/depth3/lr0.1. Inference up to128 rows, exact width and bin domain, model probability or regression output, no externally calibrated probability or accuracy promise.

The owner supplies its own labelled data at startup; no pre-trained artifact or private data is shipped. No arbitrary serialized model upload, public training endpoint, external provider, tools, automatic action, policy authorization or paid metering. The native inference result is advisory. Request payload is not retained; the model exists only in process; changing source data requires deliberate restart and creates a new SHA-256 provenance identifier. SHA is input identity, not proof of training quality.

## Build and install on Linux

From this exact owner source, with the engine's pinned repositories readable:
```bash
cd service
cargo generate-lockfile
cargo build --locked --release
cargo test --locked
```
The standalone service lock is not committed in this checkpoint. Resolve and record it before releasing; the existing root engine lock is unchanged. The native adapter was compiled directly against the previously qualified exact owner engine and transport artifacts, not a fresh Cargo package release build.

## Configure and run

Provide an owner-managed JSON dataset file following the schema below. Keep it private; public source has only synthetic test values. Generate a distinct 64-lowercase-hex-character random operator bearer using your own secret manager and store the exact 64 bytes (no newline) in a mode-0600 file. Never place secrets in source or shell history. Set absolute paths:
```bash
export WEBFOLD_SERVICE_TOKEN_FILE=/run/secrets/boost-token
export WEBFOLD_SERVICE_MODEL_FILE=/run/private/boost-training.json
export WEBFOLD_SERVICE_LISTEN=127.0.0.1:8787
./target/release/boost-api
```
The process fits the operator dataset once before binding. Missing/malformed data or secret prevents startup. /health confirms configured native service, /contract.json describes the exact API. To invoke /v1/predict, use an HTTP client with the existing operator bearer and application/json; inject the bearer privately through your client, not command-line history. Responses contain advisory_only=true and exact operator_data_sha256.

Example public synthetic input (not release weights, not real records):
```json
{"rows":[[0],[0],[0],[0],[1],[1],[1],[1],[2],[2],[2],[2],[3],[3],[3],[3]],"targets":[0,0,0,0,1,1,1,1,5,5,5,5,10,10,10,10],"n_bins":4,"task":"regression"}
```
Query:
```json
{"rows":[[0],[3],[null]]}
```

Use the authenticated POST /v1/predict. The body limit is 64 KiB and 5s read timeout; one CPU slot, no fitting on request, no request logs, duplicate Authorization refused, browser Origin refused, no CORS. Startup file max1MiB. Auth is the independent operator's bearer, *not* a hosted Webfold API key or tenant registry. Do not share tokens between independent deployments.

## Docker / Kubernetes / Cloudflare

After the exact release binary is qualified, build your own nonroot image using it, not an unrelated upstream image. Mount the token and dataset separately as read-only operator secrets; never bake them into layers. Explicit WEBFOLD_SERVICE_PRIVATE_NETWORK=1 and WEBFOLD_SERVICE_LISTEN=0.0.0.0:8787 only for private container network. Map host loopback or use a private ClusterIP service with NetworkPolicy restricting authorized caller pods; TLS termination and no external ingress. Do not allocate public resources before review. No egress needed for this engine. One replica simplest; every replica must verify identical data hash/config and fit before readiness. Docker/Kubernetes deployment is unexecuted here.

Cloudflare can proxy a fixed private native origin after owner auth+TLS qualification; this Rust native host was not built to WASM and no public Worker route is supplied. A pure inference component may later use a separately qualified Worker model representation; do not run fitting in untrusted request paths.

## Qualification

Exact engine commit 517bfa1a2f877371aea1b7f7051110f50a11bb2e; native Rust adapter compiled using cached owner engine and Apeiron v0.2.0 e98d525, Axum0.8.9/Tokio1.55 and subtle2.6.1. Two native tests passed (real fit/inference and actual Axum route: missing/incorrect/duplicate bearer, invalid input, exact serialized native result and dataset provenance). Actual loopback TCP HTTP integration passed with synthetic owner data and token; native endpoint returned authenticated input-derived output and rejected missing/duplicate credentials. No external weights, paid services or real credentials, no deployment/release. Root engine quality/evaluation is not implied by this transport test. Fresh standalone locked Cargo package build remains a release gate.
