"""ColBERT region-selection compressor implementations."""

import time
from typing import List

import torch

from chunk import CacheableChunk, RetrievableChunk
from compressor.methods.base import ColBERTWindowCompressorBase
from compressor.methods.scoring import (
    aggregate_sentence_maxsim,
    sentence_token_maxsim,
)
from materialize.colbert.representation_store import ColBERTWindowArtifact


def _validate_retrieval_chunk_larger_than_region(
    retrieval_chunk_size: int, region_token_budget: int
) -> None:
    if isinstance(retrieval_chunk_size, bool) or not isinstance(
        retrieval_chunk_size, int
    ):
        raise ValueError(
            "DB build manifest retrievable_chunk_size must be an integer, "
            f"got {retrieval_chunk_size!r}"
        )
    if retrieval_chunk_size <= 0:
        raise ValueError(
            "DB build manifest retrievable_chunk_size must be positive, "
            f"got {retrieval_chunk_size}"
        )
    if retrieval_chunk_size <= region_token_budget:
        raise ValueError(
            "retrieval chunk size must be larger than the ColBERT region budget: "
            f"retrieval_chunk_size={retrieval_chunk_size}, "
            f"region_token_budget={region_token_budget}"
        )


class ColBERTSlidingRegionCompressor(ColBERTWindowCompressorBase):
    """Score overlapping sentence regions and retain them under a final budget."""

    def __init__(
        self,
        *,
        artifact: ColBERTWindowArtifact,
        token_budget: int | None = None,
        query_maxlen: int | None = None,
        query_truncation_side: str = "right",
    ):
        super().__init__(
            artifact=artifact,
            token_budget=token_budget,
            query_maxlen=query_maxlen,
            query_truncation_side=query_truncation_side,
        )
        self._sliding_region_spec_cache = {}
        self.region_token_budget = self.artifact.region_token_budget
        if self.region_token_budget <= self.encoder.doc_token_overhead:
            raise ValueError(
                "sliding region token budget must be larger than ColBERT document token overhead, "
                f"got {self.region_token_budget}"
            )
        _validate_retrieval_chunk_larger_than_region(
            artifact.db_manifest.get("retrievable_chunk_size"), self.region_token_budget
        )

    def warmup_query_encoder(self) -> float:
        started = time.perf_counter()
        super().warmup_query_encoder()
        self.query_encoder_warmup_time = time.perf_counter() - started
        return self.query_encoder_warmup_time

    def clear_inter_batch_cache(self) -> None:
        super().clear_inter_batch_cache()
        self._sliding_region_spec_cache.clear()

    @staticmethod
    def _source_parent_document_id(doc: RetrievableChunk) -> str:
        metadata = getattr(doc, "metadata", {}) or {}
        parent_doc_id = metadata.get("parent_doc_id")
        if isinstance(parent_doc_id, str) and parent_doc_id:
            return parent_doc_id
        raise ValueError(
            f"retrieval chunk {getattr(doc, 'id', '')!r} has no source parent document ID"
        )

    @staticmethod
    def _build_region_document(
        doc: RetrievableChunk, selected_cacheables: list[CacheableChunk]
    ) -> RetrievableChunk:
        source_order_by_id = {
            str(cacheable.id): source_idx
            for source_idx, cacheable in enumerate(doc.cacheables)
        }

        def source_order(cacheable: CacheableChunk) -> int:
            if not cacheable.sentence_ids:
                raise ValueError(
                    f"selected ColBERT region {cacheable.id!r} has no source IDs"
                )
            first_source_id = str(cacheable.sentence_ids[0])
            if first_source_id not in source_order_by_id:
                raise ValueError(
                    "selected ColBERT region references a source ID outside its "
                    f"retrieval chunk: region={cacheable.id!r}, "
                    f"source_id={first_source_id!r}, chunk={doc.id!r}"
                )
            return source_order_by_id[first_source_id]

        cloned = doc.clone()
        cloned.cacheables = [
            cacheable.clone()
            for cacheable in sorted(selected_cacheables, key=source_order)
        ]
        return cloned

    def _sliding_region_cache_key(
        self, doc: RetrievableChunk, cacheables: list[CacheableChunk]
    ):
        return (
            str(doc.id),
            self.region_token_budget,
            tuple(str(getattr(cacheable, "id", "")) for cacheable in cacheables),
        )

    def _cached_sliding_region_specs(
        self, doc: RetrievableChunk, cacheables: list[CacheableChunk]
    ):
        """Read the stored region membership from the search result metadata."""

        cache_key = self._sliding_region_cache_key(doc, cacheables)
        cached = self._sliding_region_spec_cache.get(cache_key)
        if cached is not None:
            return cached

        region_specs = self.artifact.region_specs_for_doc(doc, self.region_token_budget)

        self._sliding_region_spec_cache[cache_key] = region_specs
        return region_specs

    def _sliding_regions_for_doc(
        self,
        doc: RetrievableChunk,
        chunk_idx: int,
    ):
        """Attach one retrieved chunk's runtime data to its materialized regions."""

        cacheables = [
            cacheable
            for cacheable in getattr(doc, "cacheables", []) or []
            if cacheable.text
        ]
        if not cacheables:
            return []
        parent_doc_id = self._source_parent_document_id(doc)
        vectors = self.artifact.vectors_for_doc(doc)

        region_specs = self._cached_sliding_region_specs(doc, cacheables)

        regions = []
        for center_idx, selected_indices in region_specs:
            regions.append(
                {
                    "chunk_idx": chunk_idx,
                    "region_id": f"{doc.id}::sliding_region_{center_idx}",
                    "parent_doc_id": parent_doc_id,
                    "selected_indices": selected_indices,
                    "source_cacheables": cacheables,
                    "source_vectors": vectors,
                }
            )
        return regions

    @staticmethod
    def _sentence_score_cache_key(region, idx: int):
        cacheables = region["source_cacheables"]
        source_key = id(region["source_vectors"])
        return (source_key, idx, str(cacheables[idx].id))

    def _score_sliding_regions_vectorized(
        self,
        query_vector: torch.Tensor,
        regions,
    ) -> list[float]:
        """Score overlapping regions while computing each unique sentence once."""

        if not regions:
            return []

        sentence_index_by_key: dict[tuple, int] = {}
        sentence_vectors = []
        region_sentence_indices = []

        for region in regions:
            indices = []
            source_vectors = region["source_vectors"]
            for idx in region["selected_indices"]:
                cache_key = self._sentence_score_cache_key(region, idx)
                sentence_idx = sentence_index_by_key.get(cache_key)
                if sentence_idx is None:
                    sentence_idx = len(sentence_vectors)
                    sentence_index_by_key[cache_key] = sentence_idx
                    sentence_vectors.append(source_vectors[idx])
                indices.append(sentence_idx)
            region_sentence_indices.append(indices)

        if not sentence_vectors:
            return [float("-inf")] * len(regions)

        sentence_scores = sentence_token_maxsim(query_vector, sentence_vectors)
        return aggregate_sentence_maxsim(sentence_scores, region_sentence_indices)

    def _make_region_run_cacheables(self, region, selected_indices):
        runs = []
        current_run = []
        previous_idx = None
        for idx in selected_indices:
            if previous_idx is not None and idx != previous_idx + 1:
                if current_run:
                    runs.append(current_run)
                current_run = []
            current_run.append(idx)
            previous_idx = idx
        if current_run:
            runs.append(current_run)

        cacheables = []
        source_cacheables = region["source_cacheables"]
        for run in runs:
            run_cacheables = [source_cacheables[idx] for idx in run]
            cacheables.append(
                CacheableChunk(
                    id=f"{region['region_id']}::dedup_{run[0]}_{run[-1]}",
                    text=" ".join(cacheable.text for cacheable in run_cacheables),
                    parent_doc_id=region["parent_doc_id"],
                    sentence_ids=[cacheable.id for cacheable in run_cacheables],
                    sentence_texts=[cacheable.text for cacheable in run_cacheables],
                )
            )
        return cacheables

    def _select_sliding_regions_with_scores(
        self,
        scored_regions,
        token_budget: int | None = None,
    ):
        """Select scored regions, deduplicating sentences shared by overlaps."""

        if token_budget is None:
            raise ValueError("token_budget is required for region selection")
        self._cacheable_token_lens(
            self._unique_cacheables(
                [
                    source
                    for _, region in scored_regions
                    for source in region["source_cacheables"]
                ]
            )
        )
        selected_cacheables = []
        selected_sentence_ids = set()
        used_tokens = 0
        for _, region in scored_regions:
            novel_indices = []
            novel_token_count = 0
            for idx in region["selected_indices"]:
                source = region["source_cacheables"][idx]
                if source.id in selected_sentence_ids:
                    continue
                token_len = self._cacheable_token_len(source)
                novel_indices.append(idx)
                novel_token_count += token_len

            if not novel_indices:
                continue

            # Discard an overflowing candidate and stop.
            used_tokens += novel_token_count
            if used_tokens > token_budget:
                break

            for idx in novel_indices:
                selected_sentence_ids.add(region["source_cacheables"][idx].id)
            selected_cacheables.extend(
                (region["chunk_idx"], cacheable)
                for cacheable in self._make_region_run_cacheables(region, novel_indices)
            )

            if used_tokens >= token_budget:
                break

        return selected_cacheables

    def compress_batch_top_k_docs(
        self,
        batch_top_k_docs: List[List[RetrievableChunk]],
        batch_queries: List[str],
        *,
        token_budget: int | None = None,
    ):
        query_vectors = self.encoder.encode_queries(batch_queries)
        summarized_batches = []

        for docs, query_vector in zip(batch_top_k_docs, query_vectors):
            summarized_docs = [self._build_unselected_document(doc) for doc in docs]
            budget = self.token_budget if token_budget is None else token_budget
            self.artifact.prefetch_docs(docs)
            regions = []
            for chunk_idx, doc in enumerate(docs):
                regions.extend(self._sliding_regions_for_doc(doc, chunk_idx))
            if not regions:
                summarized_batches.append(summarized_docs)
                continue

            region_scores = self._score_sliding_regions_vectorized(
                query_vector, regions
            )
            scored_regions = list(zip(region_scores, regions))
            scored_regions.sort(key=lambda item: item[0], reverse=True)
            selected_by_doc: dict[int, list[CacheableChunk]] = {}
            selected_cacheables = self._select_sliding_regions_with_scores(
                scored_regions,
                token_budget=budget,
            )
            for chunk_idx, cacheable in selected_cacheables:
                selected_by_doc.setdefault(chunk_idx, []).append(cacheable)

            for chunk_idx, selected_cacheables in selected_by_doc.items():
                summarized_docs[chunk_idx] = self._build_region_document(
                    docs[chunk_idx], selected_cacheables
                )
            summarized_batches.append(summarized_docs)

        return summarized_batches
