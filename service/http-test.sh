#!/usr/bin/env bash
set -euo pipefail
binary="$1"
dataset="$2"
query="$3"
endpoint="$4"
port="$5"
root="$(mktemp -d)"
trap '[[ -z "${pid:-}" ]] || kill "$pid" 2>/dev/null || true; rm -rf -- "$root"' EXIT
umask 077
# Public synthetic fixture token only; never reuse as a real credential.
printf '%s' '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef' >"$root/token"
export WEBFOLD_SERVICE_TOKEN_FILE="$root/token" WEBFOLD_SERVICE_MODEL_FILE="$dataset" WEBFOLD_SERVICE_LISTEN="127.0.0.1:$port"
"$binary" >"$root/log" 2>&1 & pid=$!
for i in {1..100}; do if curl --silent --fail --max-time 1 "http://127.0.0.1:$port/health" >"$root/health"; then break; fi; sleep .05; done
kill -0 "$pid"
call(){ curl --silent --show-error --max-time 5 -o "$root/result" -w '%{http_code}' "$@"; }
[[ "$(call -X POST -H 'Content-Type: application/json' --data-binary @"$query" "http://127.0.0.1:$port$endpoint")" == 401 ]]
# curl reads synthetic bearer header from file, no actual secret in argv or logs.
printf 'Authorization: Bearer %s\n' "$(cat "$root/token")" >"$root/header"
[[ "$(call -H @"$root/header" -H 'Content-Type: application/json' --data-binary @"$query" "http://127.0.0.1:$port$endpoint")" == 200 ]]
grep -q '"advisory_only":true' "$root/result"
grep -q "$(sha256sum "$dataset" | cut -d' ' -f1)" "$root/result"
[[ "$(call -H @"$root/header" -H 'Authorization: Bearer duplicate' -H 'Content-Type: application/json' --data-binary @"$query" "http://127.0.0.1:$port$endpoint")" == 401 ]]
cat "$root/health"
echo; echo 'native owner HTTP integration passed'
