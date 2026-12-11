# CASS🍺

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#setup)
[![Docs](https://img.shields.io/badge/Docs-blue)](https://eastskim48.github.io/subchunk-rag/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Context Assembly via Subchunk Selection (CASS) decouples retrieval and prompting granularity in RAG, combining wide chunk retrieval for high evidence coverage with fine-grained subchunk selection for compact, evidence-rich prompts.

## Setup

Run the shell commands from the repository root in a Python 3.13 environment.
The default build and evaluation use an NVIDIA graphics processing unit (GPU)
with a driver compatible with PyTorch's CUDA 12.4 runtime.

```bash
python -m pip install .
```

Running the examples requires model files for
[`meta-llama/Llama-3.1-8B-Instruct`][llama] and [`lightonai/LateOn`][lateon].
These files are downloaded from Hugging Face as needed at runtime.

<details>
<summary>Hugging Face login</summary>

Before the first datastore build or evaluation, request access to
[`meta-llama/Llama-3.1-8B-Instruct`][llama] on Hugging Face, then sign in with
an account that has access.

```bash
hf auth login
```

</details>

[llama]: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
[lateon]: https://huggingface.co/lightonai/LateOn

<details>
<summary>How to set <code>.env</code> using <code>.env.sample</code></summary>

On a fresh checkout, create the local `.env` file. `DATASET_PREFIX` defaults to
`datasets/` relative to the repository root. Set `DATASET_PREFIX` in `.env`
before sourcing it to use another location.

```bash
cp .env.sample .env
```

For another dataset, set `DATASET` in `.env` before sourcing it.

| Dataset | `DATASET` |
| --- | --- |
| Natural Questions | `dapr-nq-open` |
| BioASQ | `bioasq` |
| NewsQA | `newsqa` |
| COVID-QA | `covid-qa` |

To reuse an existing datastore for that dataset, set `DATASTORE_DIR` to its path.

```bash
set -a
source ./.env
set +a
```

</details>

## Prepare Dataset

This guide uses the custom COVID-QA dataset as an example.

```bash
./scripts/datasets/get_covid_qa.sh
```

For other datasets, see the [dataset preparation guide](scripts/datasets/README.md).

## Preprocess

Build the datastore from documents at `DOCS_DIR` with `CASSBuilder.build()`.

```bash
./scripts/build_data_store.sh
```

After the build, the default dataset layout looks like this.

```text
datasets/covid-qa/
├── documents/
├── questions/query.jsonl
├── answers/answer.jsonl
└── datastore/
    ├── db/
    └── cass/
```

## Evaluate

- Default engine — Hugging Face Transformers
- Default retrieval and batch size — `--top_k 20`, `--bsz 4`
- Compression budget — `--token_budget N`

```bash
./scripts/eval.sh --token_budget 1000
```

To use vLLM, run the following in an environment with compatible vLLM and `cass` installations.

```bash
./scripts/eval.sh --llm_engine vllm --token_budget 1000
```

`OUTPUT_DIR` sets the directory for predictions and `summary.jsonl`.
The default is `outputs/`.

```text
outputs/
├── predictions_2026-12-08_15-52-32.422146775Z.jsonl
└── summary.jsonl
```

## Use from Python

With `.env` loaded in your shell, pass `DATASTORE_DIR` to `CASS.load()`.
It opens `cass/` and its paired search index.

```python
import os

from cass import CASS

cass = CASS.load(os.environ["DATASTORE_DIR"])
result = cass.retrieve_context(
    "What are the symptoms of COVID-19?", top_k=20, token_budget=1000
)
print(result.context)
```
