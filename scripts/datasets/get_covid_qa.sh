#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"
DATASET_PREFIX="${DATASET_PREFIX:-$PROJECT_ROOT/datasets}"
exec python -m scripts.datasets.covid_qa.prepare \
    --output-dir "${DATASET_PREFIX%/}/covid-qa" "$@"
