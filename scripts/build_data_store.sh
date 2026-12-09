#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

: "${DATASTORE_DIR:?Set DATASTORE_DIR to the new data store directory}"

dataset="${DATASET:-newsqa}"

CHROMA_EMBED_DEVICE=cpu python "$REPO_ROOT/src/entrypoint/build_cass_store.py" \
    --docs_dir "${DOCS_DIR:-$dataset/documents}" \
    --datastore_dir "$DATASTORE_DIR" \
    --context_budget "${CASS_CONTEXT_BUDGET:-180}" \
    --encoding_batch_size "${CASS_ENCODING_BATCH_SIZE:-1024}"
