"""Load a CASS store and retrieve context for queries."""

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import Literal

from transformers import AutoTokenizer

from chunk import CacheableChunk, RetrievableChunk
from compressor.methods.region import ColBERTSlidingRegionCompressor
from materialize.colbert.representation_store import (
    ColBERTWindowArtifact,
    read_referenced_db_manifest,
    read_store_metadata,
)
from prompt import DEFAULT_SYSTEM_PROMPT, PromptProcessor, clean_answer
from vectordb import ChromaDB, VectorDB


@dataclass(frozen=True)
class CASSContext:
    """Selected text and its input to the generation engine."""

    chunks: list[str]
    context: str
    message: str | list[dict[str, str]]
    query: str


@dataclass(frozen=True)
class PreparedQuery:
    query: str
    chunks: list[RetrievableChunk]
    prompt_token_ids: list[int]

    @property
    def prompt(self) -> dict[str, list[int]]:
        return {"prompt_token_ids": self.prompt_token_ids}


@dataclass(frozen=True)
class Answer:
    request: PreparedQuery
    text: str
    generated_token_count: int


class CASS:
    """Reuse the store, search index, and query encoder across requests."""

    def __init__(
        self,
        artifact_dir: str | Path | None,
        *,
        retriever: VectorDB | None = None,
        compressor: ColBERTSlidingRegionCompressor | None = None,
    ):
        """Open an artifact or reuse an existing retriever and optional compressor."""
        self._artifact_dir = None
        self.tokenizer_name = None
        if artifact_dir is not None:
            self._artifact_dir = Path(artifact_dir).resolve()
            config, _ = read_store_metadata(self._artifact_dir)
            reference = config["db_manifest"]
            manifest = read_referenced_db_manifest(
                artifact_dir=self._artifact_dir, reference=reference
            )
            self.tokenizer_name = manifest["tokenizer_name"]
            db_dir = (self._artifact_dir / reference["path"]).resolve().parent
            retriever = ChromaDB(str(db_dir))
        if retriever is None:
            raise ValueError("provide a representation store or a retriever")
        self._db = retriever
        self._compressor = compressor
        self._selection_lock = Lock()

    @classmethod
    def load(cls, datastore_dir: str | Path) -> "CASS":
        """Open a datastore and its paired search index."""
        return cls(Path(datastore_dir) / "cass")

    def retrieve_batch(
        self, queries: Sequence[str], *, top_k: int = 20
    ) -> list[list[RetrievableChunk]]:
        """Retrieve chunks with their stored text."""
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if isinstance(queries, str) or any(
            not isinstance(q, str) or not q.strip() for q in queries
        ):
            raise ValueError("queries must be a sequence of nonblank strings")
        if not queries:
            return []
        return self._retrieve_batch(list(queries), top_k=top_k)

    def _retrieve_batch(
        self, queries: list[str], *, top_k: int
    ) -> list[list[RetrievableChunk]]:
        return self._db.find_top_k_docs(top_k=top_k, queries=queries)

    @staticmethod
    def _full_context(chunk: RetrievableChunk) -> RetrievableChunk:
        # Keep the whole retrieved chunk as one passage, even at sentence overlaps.
        context = copy(chunk)
        context.cacheables = [CacheableChunk(id=chunk.id, text=chunk.text)]
        return context

    def compress_batch(
        self,
        queries: Sequence[str],
        retrieved: list[list[RetrievableChunk]],
        *,
        token_budget: int,
    ) -> list[list[RetrievableChunk]]:
        """Compress pre-retrieved chunks using a positive token budget."""
        if isinstance(queries, str) or len(queries) != len(retrieved):
            raise ValueError("provide one retrieval result per query")
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        if not queries:
            return []
        with self._selection_lock:
            if self._compressor is None:
                if self._artifact_dir is None:
                    raise ValueError("compression requires a representation store")
                self._compressor = ColBERTSlidingRegionCompressor(
                    artifact=ColBERTWindowArtifact(self._artifact_dir),
                    token_budget=token_budget,
                )
            self._compressor.clear_inter_batch_cache()
            return self._compressor.compress_batch_top_k_docs(
                batch_top_k_docs=retrieved,
                batch_queries=list(queries),
                token_budget=token_budget,
            )

    def search_batch(
        self,
        queries: Sequence[str],
        *,
        top_k: int = 20,
        token_budget: int | None = None,
    ) -> list[list[RetrievableChunk]]:
        retrieved = self.retrieve_batch(queries, top_k=top_k)
        if token_budget is None:
            return [
                [self._full_context(chunk) for chunk in batch] for batch in retrieved
            ]
        return self.compress_batch(queries, retrieved, token_budget=token_budget)

    def search(
        self, query: str, *, top_k: int = 20, token_budget: int | None = None
    ) -> list[RetrievableChunk]:
        return self.search_batch([query], top_k=top_k, token_budget=token_budget)[0]

    @staticmethod
    def _context_texts(chunks: Sequence[RetrievableChunk]) -> list[str]:
        return [unit.text for chunk in chunks for unit in chunk.cacheables]

    def retrieve_context(
        self,
        query: str,
        *,
        top_k: int = 20,
        token_budget: int | None = None,
        template: Literal["raw", "chat"] = "chat",
        retrieved: list[RetrievableChunk] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> CASSContext:
        """Retrieve context and assemble the requested input for generation."""
        if template not in ("raw", "chat"):
            raise ValueError("template must be 'raw' or 'chat'")
        if token_budget is None:
            if retrieved is None:
                (retrieved,) = self.retrieve_batch([query], top_k=top_k)
            chunks = [self._full_context(chunk) for chunk in retrieved]
        elif retrieved is None:
            chunks = self.search(query, top_k=top_k, token_budget=token_budget)
        else:
            (chunks,) = self.compress_batch(
                [query], [retrieved], token_budget=token_budget
            )
        passages = self._context_texts(chunks)
        processor = PromptProcessor(tokenizer=None, system_prompt=system_prompt)
        message = (
            processor.build_qa_prompt(query, passages)
            if template == "raw"
            else processor.build_chat_messages(query, passages)
        )
        return CASSContext(
            chunks=passages,
            context=processor.format_passages(passages).removesuffix("\n\n"),
            message=message,
            query=query,
        )

    @cached_property
    def _prompt_processor(self) -> PromptProcessor:
        if self.tokenizer_name is None:
            raise ValueError("generation helpers require a representation store")
        tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name, truncation_side="left"
        )
        return PromptProcessor(tokenizer, DEFAULT_SYSTEM_PROMPT, "chat_system_user")

    def prepare_vllm(
        self,
        queries: Sequence[str],
        *,
        chunks_by_query: Sequence[list[RetrievableChunk]] | None = None,
        top_k: int = 20,
        token_budget: int | None = None,
    ) -> list[PreparedQuery]:
        """Prepare prompts from supplied context, or retrieve and select it."""
        if chunks_by_query is not None and token_budget is not None:
            raise ValueError("pass either prepared chunks or token_budget")
        selected = (
            self.search_batch(queries, top_k=top_k, token_budget=token_budget)
            if chunks_by_query is None
            else chunks_by_query
        )
        if isinstance(queries, str) or len(selected) != len(queries):
            raise ValueError("provide one selected chunk list per query")
        if not selected:
            return []
        processor = self._prompt_processor
        return [
            PreparedQuery(
                query=query,
                chunks=chunks,
                prompt_token_ids=processor.tokenizer(
                    processor.build_qa_prompt(
                        query,
                        self._context_texts(chunks),
                    ),
                    add_special_tokens=True,
                    truncation=False,
                )["input_ids"],
            )
            for query, chunks in zip(queries, selected, strict=True)
        ]

    def answer_batch(
        self,
        queries: Sequence[str],
        *,
        llm,
        sampling_params,
        chunks_by_query: Sequence[list[RetrievableChunk]] | None = None,
        top_k: int = 20,
        token_budget: int | None = None,
    ) -> list[Answer]:
        """Use a vLLM LLM instance with the store's tokenizer and one completion per query."""
        requests = self.prepare_vllm(
            queries,
            chunks_by_query=chunks_by_query,
            top_k=top_k,
            token_budget=token_budget,
        )
        if not requests:
            return []
        outputs = llm.generate(
            [request.prompt for request in requests], sampling_params, use_tqdm=False
        )
        answers = []
        for request, output in zip(requests, outputs, strict=True):
            if len(output.outputs) != 1:
                raise ValueError("answer_batch requires one vLLM completion per query")
            completion = output.outputs[0]
            answers.append(
                Answer(
                    request, clean_answer(completion.text), len(completion.token_ids)
                )
            )
        return answers

    def answer(
        self,
        query: str,
        *,
        llm,
        sampling_params,
        chunks: list[RetrievableChunk] | None = None,
        top_k: int = 20,
        token_budget: int | None = None,
    ) -> Answer:
        return self.answer_batch(
            [query],
            llm=llm,
            sampling_params=sampling_params,
            chunks_by_query=None if chunks is None else [chunks],
            top_k=top_k,
            token_budget=token_budget,
        )[0]
