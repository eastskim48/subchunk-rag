"""Run the CASS evaluation with vLLM generation and native engine statistics."""

import json
import os
import sys
from functools import partial
from pathlib import Path

import fire
import torch
from transformers import AutoTokenizer

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from entrypoint.evaluation import InferenceTimeLog, QueryProcessor, run_evaluation
from prompt import DEFAULT_SYSTEM_PROMPT, PromptProcessor, clean_answer

_LATENCY_METRICS = {
    "vllm:time_to_first_token_seconds": "first_token",
    "vllm:inter_token_latency_seconds": "inter_token",
    "vllm:e2e_request_latency_seconds": "request_end_to_end",
    "vllm:request_queue_time_seconds": "queue",
    "vllm:request_prefill_time_seconds": "prefill",
    "vllm:request_decode_time_seconds": "decode",
}


class VLLMModel:
    def __init__(
        self, model_name, load_in_4bit=False, prompt_format="chat_system_user"
    ):
        from vllm import LLM

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.prompt_processor = PromptProcessor(
            self.tokenizer, DEFAULT_SYSTEM_PROMPT, prompt_format
        )
        limits = {
            name: int(os.environ[variable])
            for name, variable in (
                ("max_model_len", "VLLM_MAX_MODEL_LEN"),
                ("max_num_seqs", "VLLM_MAX_NUM_SEQS"),
            )
            if variable in os.environ
        }
        self.llm = LLM(
            model=model_name,
            dtype="float16",
            quantization="bitsandbytes" if load_in_4bit else None,
            seed=torch.initial_seed(),
            enable_prefix_caching=False,
            disable_log_stats=False,
            gpu_memory_utilization=float(
                os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.9")
            ),
            **limits,
        )

    def generate_response(self, inputs, max_new_tokens=100):
        from vllm import SamplingParams

        encoded = self.prompt_processor.tokenize_full_prompts(inputs, device=None)
        token_ids = [
            row[mask.bool()].tolist()
            for row, mask in zip(
                encoded["input_ids"], encoded["attention_mask"], strict=True
            )
        ]
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in token_ids],
            SamplingParams(temperature=0, max_tokens=max_new_tokens),
            use_tqdm=False,
        )
        if [output.prompt_token_ids for output in outputs] != token_ids:
            raise ValueError("vLLM outputs do not match the submitted prompt tokens")
        generated = [list(output.outputs[0].token_ids) for output in outputs]
        responses = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return (
            InferenceTimeLog(
                prefill=None,
                decode=None,
                model_input_lengths=[len(ids) for ids in token_ids],
                generated_token_counts=[len(ids) for ids in generated],
            ),
            [clean_answer(text) for text in responses],
        )

    def latency_snapshot(self) -> dict[str, tuple[int, float]]:
        from vllm.v1.metrics.reader import Histogram

        snapshot = {name: (0, 0.0) for name in _LATENCY_METRICS.values()}
        for metric in self.llm.get_metrics():
            if isinstance(metric, Histogram) and metric.name in _LATENCY_METRICS:
                key = _LATENCY_METRICS[metric.name]
                count, seconds = snapshot[key]
                snapshot[key] = (count + metric.count, seconds + metric.sum)
        return snapshot


class VLLMQueryProcessor(QueryProcessor):
    llm_engine = "vllm"

    def _after_warmup(self):
        self._warmup_metrics = self.model.latency_snapshot()

    def process_query(self, bsz=1, max_new_tokens=100, total_num=None):
        result = super().process_query(bsz, max_new_tokens, total_num)
        stats = {}
        for name, (count, seconds) in self.model.latency_snapshot().items():
            warmup_count, warmup_seconds = self._warmup_metrics[name]
            count -= warmup_count
            seconds -= warmup_seconds
            if count:
                stats[name] = {
                    "count": count,
                    "sum_seconds": seconds,
                    "mean_seconds": seconds / count,
                }
        print(f"vLLM native request metrics: {json.dumps(stats)}", flush=True)
        result["summary"]["vllm_native_request_metrics"] = stats
        return result


main = partial(run_evaluation, VLLMQueryProcessor, VLLMModel)


if __name__ == "__main__":
    fire.Fire(main)
