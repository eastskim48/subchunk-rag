"""Shared CASS evaluation loop, generation measurements, and scoring."""

import fcntl
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import List, Optional

import torch
from tqdm import tqdm
from transformers import logging, set_seed

from cass import CASS
from chunk import RetrievableChunk
from compressor.factory import initialize_compressor
from metric.acc_metric import evaluate
from utils import parse_json_query_record
from vectordb import ChromaDB, VectorDB


@dataclass
class InferenceTimeLog:
    """Measured prefill/decode time and effective model input lengths."""

    prefill: float | None
    decode: float | None
    model_input_lengths: Optional[List[int]] = None
    generated_token_counts: Optional[List[int]] = None
    decode_steps: int = 0


class QueryProcessor:
    """Run CASS queries in batches and record evaluation measurements."""

    llm_engine = "hf"

    def __init__(
        self,
        model,
        vectordb: VectorDB,
        query_file: str,
        top_k: int = 4,
        *,
        output_dir: str | Path,
        use_compression: bool = False,
        artifact_dir: Path | None = None,
    ):
        self.query_file = query_file
        self.top_k = top_k
        self.vectordb = vectordb
        self.model = model
        seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
        timestamp = datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%d_%H-%M-%S")
        self.prediction_path = (
            Path(output_dir) / f"predictions_{timestamp}.{nanoseconds:09d}Z.jsonl"
        )
        self.use_compression = use_compression
        self.artifact_dir = artifact_dir
        self._cass = (
            CASS(artifact_dir=None, retriever=vectordb) if not use_compression else None
        )
        self._compressor = None
        if self.top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {self.top_k}")
        self.measure_prompt_stats = os.environ.get(
            "MEASURE_PROMPT_STATS", "True"
        ).strip().lower() in {
            "true",
            "1",
            "yes",
            "y",
            "on",
        }

    def _setup_compression(self):
        if self.use_compression:
            if self.artifact_dir is None:
                raise ValueError("compression requires the cass directory")
            self._compressor = initialize_compressor(
                artifact_dir=self.artifact_dir,
                db_dir=self.vectordb.db_dir,
                model_name=self.model.model_name,
            )

        self._cass_runtime = self._cass or CASS(
            artifact_dir=None, retriever=self.vectordb, compressor=self._compressor
        )

    def _retrieve_batch(self, batch_queries):
        # Keep the evaluator's existing query and top_k handling at the retriever.
        return self._cass_runtime._retrieve_batch(batch_queries, top_k=self.top_k)

    def _compress_batch(self, batch_queries, retrieved):
        if self._compressor is None:
            return retrieved
        return self._cass_runtime.compress_batch(
            batch_queries, retrieved, token_budget=self._compressor.token_budget
        )

    def _after_warmup(self):
        pass

    def _run_batch(self, batch_queries, max_new_tokens: int):
        """Run retrieval through generation for one evaluation batch."""

        batch_start = time.perf_counter()
        retrieval_start = time.perf_counter()
        batch_top_k_docs = self._retrieve_batch(batch_queries)
        retrieval_time = time.perf_counter() - retrieval_start
        retrieval_timings = getattr(self.vectordb, "last_find_timings", {}) or {}

        compress_start = time.perf_counter()
        batch_top_k_docs = self._compress_batch(batch_queries, batch_top_k_docs)
        compress_time = time.perf_counter() - compress_start

        prompt_build_start = time.perf_counter()
        if self._cass is None:
            batch_passages = [self._extract_passages(docs) for docs in batch_top_k_docs]
            batch_inputs = [
                self.model.prompt_processor.build_qa_prompt(
                    query=query, passages=passages
                )
                for passages, query in zip(batch_passages, batch_queries, strict=True)
            ]
        else:
            processor = self.model.prompt_processor
            template = (
                "chat" if processor.prompt_format == "chat_system_user" else "raw"
            )
            contexts = [
                self._cass.retrieve_context(
                    query,
                    token_budget=None,
                    template=template,
                    retrieved=docs,
                    system_prompt=processor.system_prompt,
                )
                for docs, query in zip(batch_top_k_docs, batch_queries, strict=True)
            ]
            batch_passages = [context.chunks for context in contexts]
            batch_inputs = [
                (
                    context.message
                    if isinstance(context.message, str)
                    else processor.render_chat_messages(context.message)
                )
                for context in contexts
            ]
        prompt_build_time = time.perf_counter() - prompt_build_start
        prompt_stats_time = 0.0
        nocache_prompt_stats = None
        if self.measure_prompt_stats:
            prompt_stats_start = time.perf_counter()
            nocache_prompt_stats = self._measure_nocache_prompt_stats(
                batch_passages, batch_queries, batch_inputs
            )
            prompt_stats_time = time.perf_counter() - prompt_stats_start
        generate_call_start = time.perf_counter()
        time_log, generated_texts = self.model.generate_response(
            batch_inputs, max_new_tokens=max_new_tokens
        )
        generate_call_time = time.perf_counter() - generate_call_start

        batch_latency = time.perf_counter() - batch_start
        generate_extra_time = None
        if time_log.prefill is not None and time_log.decode is not None:
            generate_extra_time = max(
                generate_call_time - time_log.prefill - time_log.decode, 0.0
            )
        return {
            "batch_passages": batch_passages,
            "generated_texts": generated_texts,
            "time_log": time_log,
            "batch_latency": batch_latency,
            "retrieval_time": retrieval_time,
            "retrieval_query_time": float(retrieval_timings.get("query_time", 0.0)),
            "retrieval_postprocess_time": float(
                retrieval_timings.get("postprocess_time", 0.0)
            ),
            "retrieval_cacheable_deserialize_time": float(
                retrieval_timings.get("cacheable_deserialize_time", 0.0)
            ),
            "compress_time": compress_time,
            "prompt_build_time": prompt_build_time,
            "prompt_stats_time": prompt_stats_time,
            "generate_call_time": generate_call_time,
            "generate_extra_time": generate_extra_time,
            "model_input_lengths": list(time_log.model_input_lengths or []),
            "generated_token_counts": list(time_log.generated_token_counts or []),
            "decode_steps": int(time_log.decode_steps),
            "nocache_prompt_stats": nocache_prompt_stats,
        }

    def process_query(
        self,
        bsz: int = 1,
        max_new_tokens: int = 100,
        total_num: Optional[int] = None,
    ):
        """Evaluate input queries in batches and write reproducible records."""

        process_start = time.perf_counter()
        elapsed = 0.0
        retrieval_elapsed = 0.0
        retrieval_query_elapsed = 0.0
        retrieval_postprocess_elapsed = 0.0
        retrieval_cacheable_deserialize_elapsed = 0.0
        compress_elapsed = 0.0
        prompt_build_elapsed = 0.0
        prompt_stats_elapsed = 0.0
        generate_call_elapsed = 0.0
        generate_extra_elapsed = 0.0
        batch_count = 0.0
        processed_queries = 0
        prefill_time = None
        decode_time = None
        output_lens = []
        output_token_lens_approx = []
        generated_token_counts = []
        batch_decode_steps = []
        nocache_runtime_prompt_lens = []
        nocache_query_lens = []
        nocache_retained_chunk_counts = []
        batch_latencies = []
        warmup_time = 0.0
        warmup_queries = 0

        setup_start = time.perf_counter()
        self._setup_compression()
        setup_time = time.perf_counter() - setup_start

        with open(self.query_file, encoding="utf-8") as f:
            warmup_line = next(f, None)
            if warmup_line is not None:
                warmup_query = parse_json_query_record(warmup_line)["query"]
                warmup_result = self._run_batch(
                    batch_queries=[warmup_query],
                    max_new_tokens=max_new_tokens,
                )
                warmup_time = warmup_result["batch_latency"]
                warmup_queries = 1
        self._after_warmup()

        with open(self.query_file, encoding="utf-8") as f:
            batch_queries = []
            batch_query_ids = []
            for line in tqdm(islice(f, total_num), total=total_num):
                query_record = parse_json_query_record(line)
                batch_query_ids.append(query_record["id"])
                batch_queries.append(query_record["query"])

                if len(batch_queries) == bsz:
                    batch_count += 1
                    current_batch_size = len(batch_queries)
                    processed_queries += current_batch_size
                    batch_result = self._run_batch(
                        batch_queries=batch_queries,
                        max_new_tokens=max_new_tokens,
                    )
                    retrieval_elapsed += batch_result["retrieval_time"]
                    retrieval_query_elapsed += batch_result["retrieval_query_time"]
                    retrieval_postprocess_elapsed += batch_result[
                        "retrieval_postprocess_time"
                    ]
                    retrieval_cacheable_deserialize_elapsed += batch_result[
                        "retrieval_cacheable_deserialize_time"
                    ]
                    compress_elapsed += batch_result["compress_time"]
                    prompt_build_elapsed += batch_result["prompt_build_time"]
                    prompt_stats_elapsed += batch_result["prompt_stats_time"]
                    generate_call_elapsed += batch_result["generate_call_time"]
                    generate_extra_elapsed += batch_result["generate_extra_time"] or 0.0
                    nocache_runtime_prompt_lens.extend(
                        batch_result["model_input_lengths"]
                    )
                    prompt_stats = batch_result["nocache_prompt_stats"]
                    if prompt_stats is not None:
                        nocache_query_lens.extend(prompt_stats["query_prompt_lens"])
                        nocache_retained_chunk_counts.extend(
                            prompt_stats["retained_chunk_counts"]
                        )

                    batch_latency = batch_result["batch_latency"]
                    time_log = batch_result["time_log"]
                    generated_texts = batch_result["generated_texts"]
                    current_generated_token_counts = batch_result[
                        "generated_token_counts"
                    ]
                    batch_passages = batch_result["batch_passages"]
                    batch_latencies.append(batch_latency)
                    batch_decode_steps.append(batch_result["decode_steps"])
                    elapsed += batch_latency
                    generated_token_counts.extend(current_generated_token_counts)
                    output_lens.extend(len(g) for g in generated_texts)
                    output_token_lens_approx.extend(
                        len(
                            self.model.tokenizer.encode(
                                g,
                                add_special_tokens=False,
                            )
                        )
                        for g in generated_texts
                    )

                    with self.prediction_path.open(
                        "x" if batch_count == 1 else "a", encoding="utf-8"
                    ) as lf:
                        for (
                            query_id,
                            query,
                            passages,
                            text,
                            generated_token_count,
                        ) in zip(
                            batch_query_ids,
                            batch_queries,
                            batch_passages,
                            generated_texts,
                            current_generated_token_counts,
                        ):
                            log_entry = {
                                "id": query_id,
                                "question": query,
                                "ctxs": self._ctxs_for_output(passages),
                                "prediction": text,
                                "generated_token_count": generated_token_count,
                            }
                            lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

                    batch_queries = []
                    batch_query_ids = []
                    if time_log.prefill is not None and time_log.decode is not None:
                        prefill_time = (prefill_time or 0.0) + time_log.prefill
                        decode_time = (decode_time or 0.0) + time_log.decode

            if batch_queries:
                batch_count += 1
                current_batch_size = len(batch_queries)
                processed_queries += current_batch_size
                batch_result = self._run_batch(
                    batch_queries=batch_queries,
                    max_new_tokens=max_new_tokens,
                )
                retrieval_elapsed += batch_result["retrieval_time"]
                retrieval_query_elapsed += batch_result["retrieval_query_time"]
                retrieval_postprocess_elapsed += batch_result[
                    "retrieval_postprocess_time"
                ]
                retrieval_cacheable_deserialize_elapsed += batch_result[
                    "retrieval_cacheable_deserialize_time"
                ]
                compress_elapsed += batch_result["compress_time"]
                prompt_build_elapsed += batch_result["prompt_build_time"]
                prompt_stats_elapsed += batch_result["prompt_stats_time"]
                generate_call_elapsed += batch_result["generate_call_time"]
                generate_extra_elapsed += batch_result["generate_extra_time"] or 0.0
                nocache_runtime_prompt_lens.extend(batch_result["model_input_lengths"])
                prompt_stats = batch_result["nocache_prompt_stats"]
                if prompt_stats is not None:
                    nocache_query_lens.extend(prompt_stats["query_prompt_lens"])
                    nocache_retained_chunk_counts.extend(
                        prompt_stats["retained_chunk_counts"]
                    )

                batch_latency = batch_result["batch_latency"]
                time_log = batch_result["time_log"]
                generated_texts = batch_result["generated_texts"]
                current_generated_token_counts = batch_result["generated_token_counts"]
                batch_passages = batch_result["batch_passages"]
                batch_latencies.append(batch_latency)
                batch_decode_steps.append(batch_result["decode_steps"])
                elapsed += batch_latency
                generated_token_counts.extend(current_generated_token_counts)
                output_lens.extend(len(g) for g in generated_texts)
                output_token_lens_approx.extend(
                    len(
                        self.model.tokenizer.encode(
                            g,
                            add_special_tokens=False,
                        )
                    )
                    for g in generated_texts
                )

                with self.prediction_path.open(
                    "x" if batch_count == 1 else "a", encoding="utf-8"
                ) as lf:
                    for query_id, query, passages, text, generated_token_count in zip(
                        batch_query_ids,
                        batch_queries,
                        batch_passages,
                        generated_texts,
                        current_generated_token_counts,
                    ):
                        log_entry = {
                            "id": query_id,
                            "question": query,
                            "ctxs": self._ctxs_for_output(passages),
                            "prediction": text,
                            "generated_token_count": generated_token_count,
                        }
                        lf.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

                if time_log.prefill is not None and time_log.decode is not None:
                    prefill_time = (prefill_time or 0.0) + time_log.prefill
                    decode_time = (decode_time or 0.0) + time_log.decode

        avg_retrieval_time_per_batch = (
            retrieval_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_retrieval_query_time_per_batch = (
            retrieval_query_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_retrieval_postprocess_time_per_batch = (
            retrieval_postprocess_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_retrieval_cacheable_deserialize_time_per_batch = (
            retrieval_cacheable_deserialize_elapsed / batch_count
            if batch_count > 0
            else 0
        )
        avg_compress_time_per_batch = (
            compress_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_prompt_build_time_per_batch = (
            prompt_build_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_prompt_stats_time_per_batch = (
            prompt_stats_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_generate_extra_time_per_batch = (
            generate_extra_elapsed / batch_count if batch_count > 0 else 0
        )
        avg_batch_time = elapsed / batch_count
        avg_generate_call_time = generate_call_elapsed / batch_count
        print(
            f"retrieval time per batch | total: {retrieval_elapsed:.4f}, avg: {avg_retrieval_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"retrieval query time per batch | total: {retrieval_query_elapsed:.4f}, "
            f"avg: {avg_retrieval_query_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"retrieval postprocess time per batch | total: {retrieval_postprocess_elapsed:.4f}, "
            f"avg: {avg_retrieval_postprocess_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"retrieval cacheable deserialize time per batch | total: {retrieval_cacheable_deserialize_elapsed:.4f}, "
            f"avg: {avg_retrieval_cacheable_deserialize_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"compress time per batch | total: {compress_elapsed:.4f}, avg: {avg_compress_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"prompt build time per batch | total: {prompt_build_elapsed:.4f}, avg: {avg_prompt_build_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"prompt stats time per batch | total: {prompt_stats_elapsed:.4f}, avg: {avg_prompt_stats_time_per_batch:.4f}",
            flush=True,
        )
        print(
            f"generate call time per batch | total: {generate_call_elapsed:.4f}, "
            f"avg: {avg_generate_call_time:.4f}",
            flush=True,
        )
        if prefill_time is not None and decode_time is not None:
            print(
                f"generate extra time per batch | total: {generate_extra_elapsed:.4f}, avg: {avg_generate_extra_time_per_batch:.4f}",
                flush=True,
            )
        avg_input_len = None
        if nocache_runtime_prompt_lens:
            avg_input_len = sum(nocache_runtime_prompt_lens) / len(
                nocache_runtime_prompt_lens
            )
            print(f"avg no-cache model input len: {avg_input_len:.4f}")
        if len(nocache_query_lens) > 0:
            print(
                f"avg no-cache query-only len: {sum(nocache_query_lens) / len(nocache_query_lens):.4f}"
            )
        if len(nocache_retained_chunk_counts) > 0:
            print(
                f"avg no-cache retained chunks: "
                f"{sum(nocache_retained_chunk_counts) / len(nocache_retained_chunk_counts):.4f}"
            )
        elif not self.measure_prompt_stats:
            print("no-cache prompt stats: disabled")
        avg_prefill_time = avg_decode_time = avg_ttft = None
        if prefill_time is not None and decode_time is not None:
            avg_prefill_time = prefill_time / batch_count
            avg_decode_time = decode_time / batch_count
            avg_ttft = (
                avg_batch_time - avg_decode_time - avg_generate_extra_time_per_batch
            )
            print(
                f"prefill per batch | total: {prefill_time:.4f}, avg: {avg_prefill_time:.4f}",
                flush=True,
            )
            print(
                f"decode per batch | total: {decode_time:.4f}, avg: {avg_decode_time:.4f}",
                flush=True,
            )
            other_time = elapsed - prefill_time - decode_time
            print(
                f"other time per batch | total: {other_time:.4f}, avg: {other_time / batch_count:.4f}",
                flush=True,
            )
        avg_output_len = sum(output_lens) / len(output_lens)
        avg_output_tokens = sum(output_token_lens_approx) / len(
            output_token_lens_approx
        )
        avg_generated_tokens = sum(generated_token_counts) / len(generated_token_counts)
        print(f"avg output lens: {avg_output_len}")
        print(f"avg output token lens (approx): {avg_output_tokens}")
        print(f"avg generated token count: {avg_generated_tokens}")
        avg_decode_step_sec = None
        if decode_time is not None:
            total_decode_steps = sum(batch_decode_steps)
            avg_decode_step_sec = (
                decode_time / total_decode_steps if total_decode_steps > 0 else 0.0
            )
            print(f"avg decode step sec: {avg_decode_step_sec}")
        print(
            f"time per batch| total: {elapsed:.4f}, avg: {avg_batch_time:.4f}",
            flush=True,
        )
        if warmup_queries > 0:
            print(
                f"warmup | queries: {warmup_queries}, batch_size: 1, time: {warmup_time:.4f}",
                flush=True,
            )
        process_total = time.perf_counter() - process_start
        measured_run_time = elapsed
        return {
            "processed_queries": processed_queries,
            "processed_batches": int(batch_count),
            "setup_time": setup_time,
            "run_time": measured_run_time,
            "process_total_time": process_total,
            "warmup_time": warmup_time,
            "warmup_queries": warmup_queries,
            "summary": {
                "llm_engine": self.llm_engine,
                "FINAL_TOKEN_BUDGET": (
                    self._compressor.token_budget
                    if self._compressor is not None
                    else None
                ),
                "input_len": avg_input_len,
                "avg_output_lens": avg_output_len,
                "avg_output_token_lens_approx": avg_output_tokens,
                "avg_generated_token_count": avg_generated_tokens,
                "avg_decode_step_sec": avg_decode_step_sec,
                "prefill_per_batch_avg_sec": avg_prefill_time,
                "decode_per_batch_avg_sec": avg_decode_time,
                "time_per_batch_avg_sec": avg_batch_time,
                "compress_time_per_batch": avg_compress_time_per_batch,
                "TTFT_per_batch": avg_ttft,
                "Retrieval_per_batch": avg_retrieval_time_per_batch,
                "generate_call_per_batch_avg_sec": avg_generate_call_time,
                "generate_extra_per_batch_avg_sec": (
                    avg_generate_extra_time_per_batch
                    if avg_prefill_time is not None
                    else None
                ),
            },
        }

    def _extract_passages(self, docs: List[RetrievableChunk]):
        passages = []
        for doc in docs:
            passages.extend(
                cacheable.text for cacheable in getattr(doc, "cacheables", [])
            )
        return passages

    def _ctxs_for_output(self, passages: List[str]):
        return [{"title": "", "text": passage} for passage in passages]

    def build_query_prompt(self, query: str):
        return self.model.prompt_processor.build_query_prompt(query)

    def _measure_nocache_prompt_stats(
        self,
        batch_passages: List[List[str]],
        batch_queries: List[str],
        prompts: List[str],
    ):
        tokenizer = self.model.tokenizer
        original_truncation_side = tokenizer.truncation_side
        try:
            tokenizer.truncation_side = "left"
            runtime_prompt_lens = [
                len(
                    tokenizer(prompt, add_special_tokens=True, truncation=True)[
                        "input_ids"
                    ]
                )
                for prompt in prompts
            ]
        finally:
            tokenizer.truncation_side = original_truncation_side

        query_prompt_lens = [
            len(
                tokenizer(
                    self.build_query_prompt(query),
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"]
            )
            for query in batch_queries
        ]

        retained_chunk_counts = []
        for passages, query_prompt_len, runtime_prompt_len in zip(
            batch_passages, query_prompt_lens, runtime_prompt_lens
        ):
            formatted_passages = [
                self.model.prompt_processor.format_passage_chunk(passage)
                for passage in passages
                if passage and passage.strip()
            ]

            available_passage_tokens = max(runtime_prompt_len - query_prompt_len, 0)
            chunk_token_lens = [
                len(
                    tokenizer(chunk_text, add_special_tokens=False, truncation=False)[
                        "input_ids"
                    ]
                )
                for chunk_text in formatted_passages
            ]
            retained_count = 0
            retained_tokens = 0
            for chunk_len in reversed(chunk_token_lens):
                if retained_tokens + chunk_len > available_passage_tokens:
                    break
                retained_tokens += chunk_len
                retained_count += 1
            retained_chunk_counts.append(retained_count)

        return {
            "runtime_prompt_lens": runtime_prompt_lens,
            "query_prompt_lens": query_prompt_lens,
            "retained_chunk_counts": retained_chunk_counts,
        }


def _coerce_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "on"}:
            return True
        if lowered in {"false", "0", "no", "n", "off"}:
            return False
    return bool(value)


def run_evaluation(
    processor_type: type[QueryProcessor],
    model_type,
    /,
    query_file: str,
    datastore_dir: str,
    dataset: Optional[str] = None,
    top_k: int = 4,
    bsz: int = 1,
    max_new_tokens: int = 20,
    total_num: Optional[int] = None,
    output_dir: str | Path = "outputs",
    answer_file: str = "answer.jsonl",
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct",
    use_compression: bool = False,
    use_cleaner: bool = False,
    model_load_in_4bit: bool = False,
    prompt_format: str = "chat_system_user",
    seed: int = 123,
    cpu_threads: int = 32,
):
    use_compression = _coerce_bool(use_compression)
    use_cleaner = _coerce_bool(use_cleaner)
    model_load_in_4bit = _coerce_bool(model_load_in_4bit)

    store = Path(datastore_dir).resolve()
    db_dir = store / "db"
    artifact_dir = store / "cass"
    if not (db_dir / "chroma.sqlite3").is_file():
        raise FileNotFoundError(db_dir / "chroma.sqlite3")
    if use_compression and not artifact_dir.is_dir():
        raise FileNotFoundError(artifact_dir)

    output_dir = Path(output_dir).resolve()
    summary_path = output_dir / "summary.jsonl"
    resolved_summary_path = summary_path.resolve()
    if resolved_summary_path in {
        Path(query_file).resolve(),
        Path(answer_file).resolve(),
    }:
        raise ValueError(f"summary output overlaps an evaluation input: {summary_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cpu_threads)
    set_seed(seed)
    total_start = time.perf_counter()
    logging.set_verbosity_error()
    init_start = time.perf_counter()
    vectordb = ChromaDB(db_dir=str(db_dir))
    processor = processor_type(
        query_file=query_file,
        vectordb=vectordb,
        model=model_type(
            model_name=model_name,
            load_in_4bit=model_load_in_4bit,
            prompt_format=prompt_format,
        ),
        top_k=top_k,
        output_dir=output_dir,
        use_compression=use_compression,
        artifact_dir=artifact_dir,
    )
    prediction_path = processor.prediction_path
    if resolved_summary_path == prediction_path:
        raise ValueError(f"summary output overlaps the prediction: {summary_path}")
    init_runtime = time.perf_counter() - init_start
    run_stats = (
        processor.process_query(
            bsz=bsz, max_new_tokens=max_new_tokens, total_num=total_num
        )
        or {}
    )
    setup_runtime = run_stats.get("setup_time", 0.0)
    run_runtime = run_stats.get("run_time", 0.0)
    process_total_runtime = run_stats.get(
        "process_total_time", setup_runtime + run_runtime
    )
    processed_queries = run_stats.get("processed_queries", 0)
    processed_batches = run_stats.get("processed_batches", 0)
    warmup_time = run_stats.get("warmup_time", 0.0)
    warmup_queries = run_stats.get("warmup_queries", 0)
    requests_per_second = batches_per_second = None
    if run_runtime > 0 and processed_queries > 0:
        requests_per_second = processed_queries / run_runtime
        print(f"throughput | requests/sec: {requests_per_second:.4f}")
    if run_runtime > 0 and processed_batches > 0:
        batches_per_second = processed_batches / run_runtime
        print(f"throughput | batches/sec: {batches_per_second:.4f}")
    if warmup_queries > 0:
        print(
            f"warmup | queries: {warmup_queries}, batch_size: 1, time: {warmup_time:.4f} seconds"
        )
    score_start = time.perf_counter()
    if dataset == "bioasq":
        from metric.bioasq_metrics import evaluate_saved_answers

        result = evaluate_saved_answers(prediction_path, answer_file, query_file)
        overall = result["overall"]
        scores = {
            "count": overall["questions"] + result["excluded_summary"],
            "exact_match": overall["em"],
            "f1": overall["f1"],
            "dataset": "bioasq",
            "evaluator": "existing_bioasq_metrics",
        }
    else:
        scores = evaluate(
            prediction_file=str(prediction_path),
            ground_truth_file=answer_file,
            dataset=dataset,
            use_cleaner=use_cleaner,
        )
    score_runtime = time.perf_counter() - score_start
    total_runtime = process_total_runtime + score_runtime
    end_to_end_runtime = time.perf_counter() - total_start
    print(f"init time: {init_runtime:.4f} seconds")
    print(f"setup time: {setup_runtime:.4f} seconds")
    print(f"run time: {run_runtime:.4f} seconds")
    print(f"process total time: {process_total_runtime:.4f} seconds")
    print(f"score time: {score_runtime:.4f} seconds")
    print(f"TOTAL: {total_runtime:.4f} seconds")
    print(f"end-to-end time: {end_to_end_runtime:.4f} seconds")

    summary = {
        "status": "ok",
        "TOP_K": top_k,
        "EVAL_BSZ": bsz,
        "RETAIN_TOKEN_RATIO": None,
        "elapsed_sec": None,
        "throughput_requests_per_sec": requests_per_second,
        "throughput_batches_per_sec": batches_per_second,
        "init_time_sec": init_runtime,
        "setup_time_sec": setup_runtime,
        "run_time_sec": run_runtime,
        "process_total_time_sec": process_total_runtime,
        "score_time_sec": score_runtime,
        "end_to_end_time_sec": end_to_end_runtime,
        "processed_batches": processed_batches,
        "warmup_time_sec": warmup_time,
        "warmup_queries": warmup_queries,
        **{
            key: scores[key]
            for key in ("count", "exact_match", "f1", "dataset", "evaluator")
        },
        **run_stats.get("summary", {}),
    }
    line = json.dumps(summary, ensure_ascii=False) + "\n"
    with summary_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(line)
