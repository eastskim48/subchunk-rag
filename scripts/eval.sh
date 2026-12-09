#!/bin/bash

usage() {
    echo "Usage: DATASTORE_DIR=/path/to/store $0 --token_budget N [--llm_engine hf|vllm] [--bsz N] [--top_k N] [--no_compression]"
}

llm_engine=hf
token_budget=
bsz=4
top_k=20
use_compression=True
while [[ $# -gt 0 ]]; do
    argument="$1"
    shift
    if [[ "$argument" == --no_compression ]]; then
        use_compression=False
        continue
    fi
    option="${argument%%=*}"
    case "$option" in
        --llm_engine) setting=llm_engine ;;
        --token_budget) setting=token_budget ;;
        --bsz) setting=bsz ;;
        --top_k) setting=top_k ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    if [[ "$argument" == *=* ]]; then
        printf -v "$setting" '%s' "${argument#*=}"
    elif [[ $# -gt 0 && "$1" != --* ]]; then
        printf -v "$setting" '%s' "$1"
        shift
    else
        echo "$option requires a value" >&2
        exit 2
    fi
done
llm_engine="${llm_engine,,}"
case "$llm_engine" in
    hf)
        export TORCHRUN_MASTER_PORT="${TORCHRUN_MASTER_PORT:-29500}"
        eval_command=(torchrun --nproc_per_node 1 --master_port "$TORCHRUN_MASTER_PORT" src/entrypoint/eval_hf.py)
        ;;
    vllm)
        eval_command=(python src/entrypoint/eval_vllm.py)
        ;;
    *)
        echo "--llm_engine must be hf or vllm: $llm_engine" >&2
        exit 2
        ;;
esac

case "${CASS_MODEL_NAME:-} ${DATASTORE_DIR:-} ${CONTRIBUTOR_WINDOW_TOKENIZER:-}" in
    *[Jj][Ii][Nn][Aa]*)
        echo "Retired model/tokenizer dependency in experiment settings" >&2
        exit 1
        ;;
esac
if [ -n "${CONTRIBUTOR_WINDOW_TOKENIZER:-}" ]; then
    echo "Region tokenizer overrides are no longer supported" >&2
    exit 1
fi

if [ -z "${DATASTORE_DIR:-}" ]; then
    echo "DATASTORE_DIR must be set" >&2
    exit 1
fi

dataset="${DATASET:-newsqa}"

export MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}"
export QUERY_FILE="${QUERY_FILE:-$dataset/questions/query.jsonl}"
export ANSWER_FILE="${ANSWER_FILE:-$dataset/answers/answer.jsonl}"
export CHROMA_EMBED_BACKEND="${CHROMA_EMBED_BACKEND:-bge_small_v1_5}"
export CHROMA_EMBED_DEVICE="${CHROMA_EMBED_DEVICE:-cpu}"
export CASS_MODEL_NAME="${CASS_MODEL_NAME:-lightonai/LateOn}"
export CASS_BATCH_SIZE="${CASS_BATCH_SIZE:-32}"
export MODEL_LOAD_IN_4BIT="${MODEL_LOAD_IN_4BIT:-False}"
export MEASURE_PROMPT_STATS="${MEASURE_PROMPT_STATS:-True}"
export USE_CLEANER="${USE_CLEANER:-False}"
export PROMPT_FORMAT="${PROMPT_FORMAT:-chat_system_user}"
export EVAL_SEED="${EVAL_SEED:-123}"
export EVAL_CPU_THREADS="${EVAL_CPU_THREADS:-32}"
export TOTAL_NUM="${TOTAL_NUM:-}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-20}"

if [ -z "$token_budget" ]; then
    echo "--token_budget must be set" >&2
    exit 1
fi
export TOKEN_BUDGET="$token_budget"

TOTAL_NUM_ARGS=()
if [ -n "$TOTAL_NUM" ]; then
    TOTAL_NUM_ARGS=(--total_num "$TOTAL_NUM")
fi

"${eval_command[@]}" \
    --dataset="$dataset" \
    --datastore_dir="$DATASTORE_DIR" \
    --query_file="$QUERY_FILE" \
    --top_k "$top_k" --max_new_tokens "$MAX_NEW_TOKENS" \
    --model_name "$MODEL_NAME" \
    --model_load_in_4bit "$MODEL_LOAD_IN_4BIT" \
    --prompt_format "$PROMPT_FORMAT" \
    --seed "$EVAL_SEED" --cpu_threads "$EVAL_CPU_THREADS" \
    --output_dir="${OUTPUT_DIR:-./outputs}" \
    --answer_file "$ANSWER_FILE" \
    --bsz "$bsz" \
    --use_cleaner "$USE_CLEANER" \
    --use_compression "$use_compression" \
    "${TOTAL_NUM_ARGS[@]}"
