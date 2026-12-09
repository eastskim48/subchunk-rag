import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from chunk import RetrievableChunk
from entrypoint import evaluation
from entrypoint.eval_hf import LLMModel
from entrypoint.eval_vllm import VLLMModel, VLLMQueryProcessor
from prompt import PromptProcessor


def padded_prompts():
    return {
        "input_ids": torch.tensor([[9, 7, 9, 8], [1, 2, 9, 3]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
    }


def test_hf_decode_keeps_real_eos_tokens_that_share_the_padding_id(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    adapter = LLMModel.__new__(LLMModel)
    adapter.tokenizer = SimpleNamespace(
        pad_token_id=9,
        eos_token_id=9,
        batch_decode=Mock(return_value=["Answer: Paris", "Rome"]),
    )
    tokens = padded_prompts()
    adapter.prompt_processor = Mock()
    adapter.prompt_processor.tokenize_full_prompts.return_value = tokens
    first = torch.cat((tokens["input_ids"], torch.tensor([[5], [9]])), dim=1)
    final = torch.cat((first, torch.full((2, 2), 9)), dim=1)
    cache = object()
    adapter.model = Mock()
    adapter.model.generate.side_effect = [
        SimpleNamespace(sequences=first, past_key_values=cache),
        SimpleNamespace(sequences=final),
    ]

    timing, answers = adapter.generate_response(["first", "second"], max_new_tokens=3)

    prefill, decode = [call.kwargs for call in adapter.model.generate.call_args_list]
    assert prefill["max_new_tokens"] == 1
    assert decode["max_new_tokens"] == 2
    assert decode["past_key_values"] is cache
    assert decode["attention_mask"].tolist() == [[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]]
    assert timing.model_input_lengths == [3, 4]
    assert timing.generated_token_counts == [2, 1]
    assert timing.decode_steps == 2
    assert answers == ["Paris", "Rome"]


def test_vllm_gets_the_effective_prompt_tokens_from_the_attention_mask(monkeypatch):
    sampling_params = Mock(return_value=object())
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(SamplingParams=sampling_params)
    )
    adapter = VLLMModel.__new__(VLLMModel)
    adapter.prompt_processor = Mock()
    adapter.prompt_processor.tokenize_full_prompts.return_value = padded_prompts()
    adapter.tokenizer = SimpleNamespace(
        batch_decode=Mock(return_value=["Paris", "Rome"])
    )
    adapter.llm = Mock()
    adapter.llm.generate.return_value = [
        SimpleNamespace(
            prompt_token_ids=ids,
            outputs=[SimpleNamespace(token_ids=answer)],
        )
        for ids, answer in [([7, 9, 8], [6, 9]), ([1, 2, 9, 3], [4])]
    ]

    timing, answers = adapter.generate_response(["first", "second"], max_new_tokens=3)

    sampling_params.assert_called_once_with(temperature=0, max_tokens=3)
    adapter.llm.generate.assert_called_once_with(
        [{"prompt_token_ids": [7, 9, 8]}, {"prompt_token_ids": [1, 2, 9, 3]}],
        sampling_params.return_value,
        use_tqdm=False,
    )
    assert timing.model_input_lengths == [3, 4]
    assert timing.generated_token_counts == [2, 1]
    assert timing.prefill is timing.decode is None
    assert answers == ["Paris", "Rome"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class FixedEvaluationModel:
    def __init__(self, model_name, load_in_4bit, prompt_format):
        self.model_name = model_name
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: text.split())
        self.prompt_processor = PromptProcessor(
            self.tokenizer, "Use the context.", prompt_format
        )
        self.requests = 0

    def generate_response(self, inputs, max_new_tokens):
        self.requests += len(inputs)
        answers = ["Paris" if "France?" in prompt else "Rome" for prompt in inputs]
        return (
            evaluation.InferenceTimeLog(
                prefill=None,
                decode=None,
                model_input_lengths=[len(prompt.split()) for prompt in inputs],
                generated_token_counts=[1] * len(inputs),
            ),
            answers,
        )

    def latency_snapshot(self):
        return {"first_token": (self.requests, 0.25 * self.requests)}


def test_evaluation_engines_share_prediction_fields_and_exclude_vllm_warmup(
    tmp_path, monkeypatch
):
    db_dir = tmp_path / "store" / "db"
    db_dir.mkdir(parents=True)
    (db_dir / "chroma.sqlite3").touch()
    questions = tmp_path / "query.jsonl"
    answers = tmp_path / "answers.jsonl"
    questions.write_text(
        '{"id":"q1","query":"Capital of France?"}\n{"id":"q2","query":"Capital of Italy?"}\n'
    )
    answers.write_text(
        '{"id":"q1","answers":["Paris"]}\n{"id":"q2","answers":["Rome"]}\n'
    )

    retriever = Mock(last_find_timings={})
    retriever.find_top_k_docs.side_effect = lambda top_k, queries: [
        [RetrievableChunk("doc", "The stored retrieval context.")] for _ in queries
    ]
    monkeypatch.setattr(evaluation, "ChromaDB", Mock(return_value=retriever))
    monkeypatch.setattr(evaluation, "set_seed", Mock())
    monkeypatch.setattr(evaluation.torch, "set_num_threads", Mock())
    monkeypatch.setattr(evaluation.logging, "set_verbosity_error", Mock())
    monkeypatch.setenv("MEASURE_PROMPT_STATS", "False")

    output_dir = tmp_path / "evaluation results"
    for processor in (evaluation.QueryProcessor, VLLMQueryProcessor):
        evaluation.run_evaluation(
            processor,
            FixedEvaluationModel,
            datastore_dir=str(tmp_path / "store"),
            query_file=str(questions),
            answer_file=str(answers),
            output_dir=output_dir,
            dataset="newsqa",
            prompt_format="raw_chunk_first",
            bsz=2,
            max_new_tokens=2,
        )

    predictions = sorted(output_dir.glob("predictions_*.jsonl"))
    assert len(predictions) == 2
    for path in predictions:
        assert re.fullmatch(
            r"predictions_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d{9}Z\.jsonl",
            path.name,
        )
    hf, vllm = [read_jsonl(path) for path in predictions]
    assert hf == vllm
    assert [row["id"] for row in hf] == ["q1", "q2"]
    assert [row["prediction"] for row in hf] == ["Paris", "Rome"]
    assert set(hf[0]) == {
        "id",
        "question",
        "ctxs",
        "prediction",
        "generated_token_count",
    }

    hf_summary, vllm_summary = read_jsonl(output_dir / "summary.jsonl")
    assert [row["llm_engine"] for row in (hf_summary, vllm_summary)] == ["hf", "vllm"]
    for row in (hf_summary, vllm_summary):
        assert "OUTPUT_FILE" not in row
        assert row["count"] == 2
        assert row["processed_batches"] == row["warmup_queries"] == 1
        assert row["exact_match"] == row["f1"] == 1.0
    assert vllm_summary["vllm_native_request_metrics"] == {
        "first_token": {"count": 2, "sum_seconds": 0.5, "mean_seconds": 0.25}
    }
