#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${WEBFOLD_SERVICE_TOKEN_FILE:?operator token file required}"
: "${WEBFOLD_SERVICE_MODEL_FILE:?operator dataset file required}"
export RAYON_NUM_THREADS=1
exec "${WEBFOLD_SERVICE_BINARY:-./build/boost-api}"
