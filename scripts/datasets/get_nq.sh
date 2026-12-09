#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATASET_PREFIX="${DATASET_PREFIX:-$PROJECT_ROOT/datasets}"
NQ_OUTPUT_DIR="${NQ_OUTPUT_DIR:-${DATASET_PREFIX%/}/dapr-nq-open}"

cd "$PROJECT_ROOT"
exec python -m scripts.datasets.nq.prepare \
    --output-dir "$NQ_OUTPUT_DIR" \
    "$@"
