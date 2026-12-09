"""Shared runtime for compressors backed by a ColBERT subchunk store."""

import os
import time

from chunk import RetrievableChunk
from compressor.base import Compressor
from compressor.token_budget import TokenBudgetMixin
from encoder.colbert import ColBERTEncoder
from materialize.colbert.representation_store import ColBERTWindowArtifact


class ColBERTWindowCompressorBase(TokenBudgetMixin, Compressor):
    """Load the contextualized artifact and query encoder used online."""

    def __init__(
        self,
        *,
        artifact: ColBERTWindowArtifact,
        token_budget: int | None = None,
        query_maxlen: int | None = None,
        query_truncation_side: str = "right",
    ):
        super().__init__()
        self.artifact = artifact
        db_dir = str(artifact.db_dir)
        self._initialize_token_budget(
            db_dir=db_dir,
            token_budget=token_budget,
            model_name=artifact.db_manifest.get("tokenizer_name"),
        )
        batch_size = int(os.getenv("CASS_BATCH_SIZE", "32"))

        import chromadb

        collection = chromadb.PersistentClient(path=db_dir).get_collection(
            "doc_collection", embedding_function=None
        )
        common = collection.metadata or {}
        if (
            common.get("regions_ready") is not True
            or common.get("region_token_budget") != artifact.region_token_budget
        ):
            raise ValueError(
                "Chroma region configuration does not match the ColBERT artifact"
            )
        print(
            "ColBERT final budget tokenizer validated: "
            f"{self.budget_tokenizer_name!r}"
        )
        if query_maxlen is None:
            query_maxlen = int(artifact.config["query_maxlen"])
        if query_maxlen < 4:
            raise ValueError(
                f"CASS_QUERY_MAXLEN must be at least 4, got {query_maxlen}"
            )
        self.encoder = ColBERTEncoder(
            model_name=artifact.config["model_name"],
            device="cpu",
            batch_size=batch_size,
            query_maxlen=query_maxlen,
            query_truncation_side=query_truncation_side,
        )
        self.query_encoder_warmup_time = 0.0

    def warmup_query_encoder(self) -> float:
        start = time.perf_counter()
        self.encoder.encode_queries(["warmup query"])
        self.query_encoder_warmup_time = time.perf_counter() - start
        return self.query_encoder_warmup_time

    def clear_inter_batch_cache(self) -> None:
        self.artifact.retrievable_vectors_cache.clear()

    @staticmethod
    def _build_unselected_document(doc: RetrievableChunk) -> RetrievableChunk:
        return RetrievableChunk(
            **doc._clone_common_kwargs(),
            cacheables=[],
            chunk_size=doc.chunk_size,
            token_count=doc.token_count,
            cache_unit=doc.cache_unit,
            token_budget=doc.token_budget,
        )
