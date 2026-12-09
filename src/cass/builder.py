"""Build a Chroma database and a CASS representation store from documents."""

import os
from collections.abc import Callable, Iterable, Sized
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from encoder.dense import env_int
from encoder.lateon import LATEON_MODEL, LATEON_REVISION
from materialize.append_document import _append_lock, _append_prepared
from materialize.colbert.materializer import build_compressed_colbert_subchunks
from materialize.colbert.representation_store import read_store_metadata
from materialize.splitter import SentenceWiseSplitter
from materialize.splitter.parser import SentenceParser
from materialize.vectordb.manifest import (
    build_db_manifest,
    read_db_build_manifest,
    write_db_build_manifest,
)
from subchunk_catalog import SubchunkWriter, load_subchunks
from vectordb import ChromaDB


@dataclass(frozen=True)
class Document:
    text: str
    id: str | None = None


def _resolve_id(document_id: str | None, exists: Callable[[str], bool]) -> str:
    if document_id is None or document_id == "":
        candidate = uuid4().hex
        while exists(candidate):
            candidate = uuid4().hex
        return candidate
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document ID must be a nonblank string")
    if exists(document_id):
        raise ValueError(f"document ID already exists: {document_id!r}")
    return document_id


class CASSBuilder:
    """Build a corpus in batches and append raw documents to a completed store."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        tokenizer_name: str = "meta-llama/Llama-3.1-8B-Instruct",
        retrievable_chunk_size: int = 512,
        context_budget: int = 180,
        db_batch_size: int = 256,
        encoding_batch_size: int = 32,
        num_centroids: int | None = None,
        device: str = "cuda",
    ):
        if not 0 < context_budget < retrievable_chunk_size:
            raise ValueError(
                "context_budget must be positive and smaller than the retrieval chunk size"
            )
        if db_batch_size <= 0 or encoding_batch_size <= 0:
            raise ValueError("batch sizes must be positive")
        self.root_dir = Path(root_dir).resolve()
        self.artifact_dir = self.root_dir / "cass"
        self.tokenizer_name = tokenizer_name
        self.retrievable_chunk_size = retrievable_chunk_size
        self.context_budget = context_budget
        self.db_batch_size = db_batch_size
        self.encoding_batch_size = encoding_batch_size
        self.num_centroids = num_centroids
        self.device = device
        self._splitters: dict[tuple[str, int, int], SentenceWiseSplitter] = {}
        self._db: ChromaDB | None = None

    def _splitter(self, tokenizer_name: str, chunk_size: int, subchunk_limit: int):
        key = (tokenizer_name, chunk_size, subchunk_limit)
        if key not in self._splitters:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
            tokenizer.model_max_length = 10**9
            lateon = AutoTokenizer.from_pretrained(
                LATEON_MODEL, revision=LATEON_REVISION
            )
            lateon.model_max_length = 10**9
            self._splitters[key] = SentenceWiseSplitter(
                tokenizer=tokenizer,
                cacheable_chunk_size=None,
                retrievable_chunk_size=chunk_size,
                max_subchunk_tokens=subchunk_limit,
                parser=SentenceParser(tokenizer, long_unit_tokenizer=lateon),
            )
        return self._splitters[key]

    @staticmethod
    def _prepare(document: Document, document_id: str, splitter: SentenceWiseSplitter):
        if not isinstance(document.text, str) or not document.text.strip():
            raise ValueError(f"document has no text: {document_id!r}")
        result = splitter.split_text(document_id, document.text)
        chunks = result.retrievable_chunks or []
        covered = {unit.id for chunk in chunks for unit in chunk.cacheables}
        if not chunks or covered != {unit.id for unit in result.chunks}:
            raise ValueError(
                f"retrieval chunks do not cover the document's subchunks: {document_id!r}"
            )
        return result.chunks, chunks

    def build(
        self, documents: Iterable[Document], *, total_documents: int | None = None
    ) -> Path:
        """Build db/ and cass/ together and return the representation directory.

        Pass total_documents for progress percentages when documents is unsized.
        """
        if self.root_dir.exists():
            raise FileExistsError(self.root_dir)
        if total_documents is None and isinstance(documents, Sized):
            total_documents = len(documents)
        self.root_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=f".{self.root_dir.name}.building-", dir=self.root_dir.parent
        ) as scratch:
            staged = Path(scratch) / "store"
            db_dir = staged / "db"
            db_dir.mkdir(parents=True)
            with tqdm(
                total=total_documents, desc="Build vector database", unit="doc"
            ) as progress:
                db = ChromaDB(str(db_dir))
                splitter = self._splitter(
                    self.tokenizer_name, self.retrievable_chunk_size, 100
                )
                document_count = self._build_database(db, documents, splitter, progress)
                write_db_build_manifest(db_dir, self._build_manifest())
            # Release the retrieval encoder before initializing LateOn on the GPU.
            del db
            build_compressed_colbert_subchunks(
                str(staged / self.artifact_dir.name),
                str(db_dir),
                context_budget=self.context_budget,
                batch_size=self.encoding_batch_size,
                num_centroids=self.num_centroids,
                device=self.device,
                use_gpu=self.device.startswith("cuda"),
                total_documents=document_count,
            )
            if self.root_dir.exists():
                raise FileExistsError(self.root_dir)
            staged.rename(self.root_dir)
        load_subchunks.cache_clear()
        return self.artifact_dir

    def _build_database(self, db, documents, splitter, progress) -> int:
        seen = set()
        pending = []
        writer = SubchunkWriter(db.db_dir)
        try:
            for document in documents:
                document_id = _resolve_id(document.id, seen.__contains__)
                subchunks, chunks = self._prepare(document, document_id, splitter)
                seen.add(document_id)
                writer.add_document(subchunks)
                pending.extend(chunks)
                while len(pending) >= self.db_batch_size:
                    db.store(pending[: self.db_batch_size])
                    del pending[: self.db_batch_size]
                progress.update(1)
            if not seen:
                raise ValueError("build requires at least one document")
            if pending:
                progress.set_postfix_str("flushing index")
                db.store(pending)
            writer.finish()
        finally:
            writer.close()
        return len(seen)

    def _build_manifest(self) -> dict:
        manifest = build_db_manifest(
            splitter="sentence",
            cacheable_chunk_size=None,
            retrievable_chunk_size=self.retrievable_chunk_size,
            max_subchunk_tokens=100,
            tokenizer_name=self.tokenizer_name,
            deduplicate_documents_by_hash=False,
            embedding_backend=os.getenv(
                "CHROMA_EMBED_BACKEND", ChromaDB.DEFAULT_EMBED_BACKEND
            ),
            db_batch_size=self.db_batch_size,
            embedding_device=os.getenv("CHROMA_EMBED_DEVICE")
            or ("cuda" if torch.cuda.is_available() else "cpu"),
            embedding_batch_size=env_int("CHROMA_EMBED_BATCH_SIZE", 128),
        )
        manifest.update(
            max_subchunk_tokenizer_name=LATEON_MODEL,
            max_subchunk_tokenizer_revision=LATEON_REVISION,
        )
        return manifest

    def add_document(self, document: Document) -> str:
        """Append a raw document with readers paused. Return its assigned ID."""
        config, _ = read_store_metadata(self.artifact_dir)
        db_dir = (self.artifact_dir / config["db_manifest"]["path"]).resolve().parent
        manifest = read_db_build_manifest(db_dir)
        if not (db_dir / "chroma.sqlite3").is_file() or manifest is None:
            raise ValueError("add_document requires the configured Chroma database")
        if (
            manifest.get("splitter") != "sentence"
            or manifest.get("max_subchunk_tokenizer_name") != LATEON_MODEL
            or manifest.get("max_subchunk_tokenizer_revision") != LATEON_REVISION
            or type(manifest.get("max_subchunk_tokens")) is not int
            or type(manifest.get("retrievable_chunk_size")) is not int
            or manifest["retrievable_chunk_size"] <= 0
        ):
            raise ValueError(
                "database must record compatible sentence splitting settings"
            )
        if self._db is None or self._db.db_dir != str(db_dir):
            self._db = ChromaDB(str(db_dir))
        db = self._db
        with _append_lock(self.artifact_dir, db) as config:

            def exists(document_id: str) -> bool:
                return bool(
                    db.db.get(
                        where={"parent_doc_id": document_id}, limit=1, include=[]
                    )["ids"]
                )

            document_id = _resolve_id(document.id, exists)
            splitter = self._splitter(
                manifest["tokenizer_name"],
                manifest["retrievable_chunk_size"],
                manifest["max_subchunk_tokens"],
            )
            subchunks, chunks = self._prepare(document, document_id, splitter)
            _append_prepared(
                self.artifact_dir,
                db,
                subchunks,
                chunks,
                config,
                device=self.device,
                batch_size=self.encoding_batch_size,
            )
        return document_id
