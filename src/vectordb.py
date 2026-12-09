"""Dense embedding adapter and Chroma-backed retrieval database."""

import abc
import copy
import os
import time
from typing import Dict, List

import chromadb
import numpy as np

from chunk import RetrievableChunk
from encoder.dense import (
    BGE_SMALL_MODEL,
    BGE_SMALL_QUERY_PREFIX,
    DenseTextEmbedder,
    env_int,
)
from subchunk_catalog import (
    cacheables_from_metadata,
    load_subchunks,
    pack_subchunk_range,
)


class DenseEmbeddingFunction:
    """Expose the shared dense encoder through Chroma's embedding interface."""

    MODEL_NAME = BGE_SMALL_MODEL

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
        batch_size: int | None = None,
        query_prefix: str | None = None,
        function_name: str | None = None,
    ):
        self.model_name = model_name
        self.device = device or os.getenv("CHROMA_EMBED_DEVICE")
        self.batch_size = (
            env_int("CHROMA_EMBED_BATCH_SIZE", 128)
            if batch_size is None
            else batch_size
        )
        self.function_name = function_name
        self.query_prefix = (
            BGE_SMALL_QUERY_PREFIX if query_prefix is None else query_prefix
        )
        self.embedder = DenseTextEmbedder(
            model_name=self.model_name,
            device=self.device,
            batch_size=self.batch_size,
        )
        self.device = self.embedder.device

    def __call__(self, input):
        return self._embed_texts_batched(list(input))

    def embed_query(self, input):
        return self._embed_texts_batched(
            [f"{self.query_prefix}{text}" for text in input]
        )

    def _embed_texts_batched(self, texts: List[str]):
        if not texts:
            return []

        embeddings = self.embedder.embed_texts(texts).numpy()
        return [np.array(row, dtype=np.float32) for row in embeddings]

    def name(self) -> str:
        sanitized = "".join(
            character if character.isalnum() else "_"
            for character in self.model_name.lower()
        ).strip("_")
        return self.function_name or f"dense_{sanitized}"

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> List[str]:
        return ["cosine", "l2", "ip"]

    @staticmethod
    def build_from_config(config: Dict[str, object]):
        batch_size = config.get("batch_size")
        return DenseEmbeddingFunction(
            model_name=str(config.get("model_name", DenseEmbeddingFunction.MODEL_NAME)),
            device=str(config["device"]) if config.get("device") else None,
            batch_size=int(batch_size) if batch_size is not None else None,
            query_prefix=(
                str(config["query_prefix"])
                if config.get("query_prefix") is not None
                else None
            ),
            function_name=(
                str(config["function_name"])
                if config.get("function_name") is not None
                else None
            ),
        )

    def get_config(self) -> Dict[str, object]:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "batch_size": self.batch_size,
            "query_prefix": self.query_prefix,
            "function_name": self.function_name,
        }

    def is_legacy(self) -> bool:
        return False

    @staticmethod
    def validate_config(config: Dict[str, object]) -> None:
        return


class VectorDB(abc.ABC):
    """Abstract retrieval/store interface used by the evaluation engine."""

    def __init__(self):
        pass

    @abc.abstractmethod
    def find_top_k_docs(self, top_k, queries: List[str]):
        pass

    @abc.abstractmethod
    def store(self, chunks: List[RetrievableChunk]):
        pass


class ChromaDB(VectorDB):
    """Persist and retrieve coarse chunks with Chroma vector search."""

    BGE_SMALL_EMBED_BACKEND = "bge_small_v1_5"
    DEFAULT_EMBED_BACKEND = BGE_SMALL_EMBED_BACKEND
    DENSE_EMBED_BACKENDS = {
        BGE_SMALL_EMBED_BACKEND: BGE_SMALL_MODEL,
    }
    DEFAULT_COLLECTION_CONFIGURATION = {
        "hnsw": {
            "space": "cosine",
            "ef_construction": 200,
            "ef_search": 200,
            "max_neighbors": 32,
            "resize_factor": 1.2,
            "sync_threshold": 1000,
        }
    }

    def __init__(self, db_dir: str):
        """Open a runtime DB using the configured retrieval embedding settings."""
        super().__init__()
        self.db_dir = os.path.realpath(db_dir)
        self.db = self._get_chroma_client(db_dir)
        self.last_find_timings = {}

    @staticmethod
    def _get_chroma_client(dir: str):
        chroma_client = chromadb.PersistentClient(path=dir)
        embed_backend = (
            os.environ.get(
                "CHROMA_EMBED_BACKEND",
                ChromaDB.DEFAULT_EMBED_BACKEND,
            )
            .strip()
            .lower()
        )
        model_name = ChromaDB.DENSE_EMBED_BACKENDS.get(embed_backend)
        if model_name is None:
            raise ValueError(
                f"unsupported CHROMA_EMBED_BACKEND={embed_backend!r}; "
                "expected 'bge_small_v1_5'"
            )
        return chroma_client.get_or_create_collection(
            name="doc_collection",
            configuration=copy.deepcopy(ChromaDB.DEFAULT_COLLECTION_CONFIGURATION),
            embedding_function=DenseEmbeddingFunction(
                model_name=model_name,
                function_name=embed_backend,
            ),
        )

    def find_top_k_docs(self, top_k: int, queries: List[str]):
        if top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {top_k}")
        if top_k == 0:
            self.last_find_timings = {
                "query_time": 0.0,
                "postprocess_time": 0.0,
                "cacheable_deserialize_time": 0.0,
            }
            return [[] for _ in queries]
        query_start = time.perf_counter()
        outputs = self.db.query(
            query_texts=queries, n_results=top_k, include=["metadatas", "documents"]
        )
        query_time = time.perf_counter() - query_start
        postprocess_start = time.perf_counter()
        cacheable_deserialize_time = 0.0
        batch_docs = []
        for i in range(len(queries)):
            ids = outputs["ids"][i]
            documents = outputs.get("documents")
            documents = documents[i] if documents is not None else [None] * len(ids)
            metadatas = outputs.get("metadatas", [[] for _ in range(len(queries))])[i]
            docs = []
            for doc_id, text, metadata in zip(ids, documents, metadatas):
                if text is None:
                    raise ValueError(f"search chunk {doc_id!r} has no stored text")
                metadata = dict(metadata or {})
                deserialize_start = time.perf_counter()
                cacheables = cacheables_from_metadata(
                    metadata, load_subchunks(self.db_dir)
                )
                cacheable_deserialize_time += time.perf_counter() - deserialize_start
                docs.append(
                    RetrievableChunk(
                        id=doc_id,
                        text=text,
                        cacheables=cacheables,
                        chunk_size=metadata.pop("chunk_size", None),
                        token_count=metadata.pop("token_count", None),
                        cache_unit=metadata.pop("cache_unit", None),
                        token_budget=metadata.pop("token_budget", None),
                        metadata=metadata,
                    )
                )
            batch_docs.append(docs)
        postprocess_time = time.perf_counter() - postprocess_start
        self.last_find_timings = {
            "query_time": query_time,
            "postprocess_time": postprocess_time,
            "cacheable_deserialize_time": cacheable_deserialize_time,
        }
        return batch_docs

    def store(self, chunks: List[RetrievableChunk]):
        metadatas = []
        for chunk in chunks:
            metadata = dict(chunk.metadata)
            metadata.pop("token_budget", None)
            ids = [cacheable.id for cacheable in chunk.cacheables]
            metadata.update(pack_subchunk_range(ids))
            metadata.pop("subchunk_ids", None)
            metadata.pop("cacheables_json", None)
            metadatas.append(metadata)
        self.db.upsert(
            documents=[chunk.text for chunk in chunks],
            ids=[chunk.id for chunk in chunks],
            metadatas=metadatas,
        )
