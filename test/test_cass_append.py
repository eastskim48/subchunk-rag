import json
from types import SimpleNamespace

import chromadb
import numpy as np
import pytest
import torch

from cass import CASS, CASSBuilder, Document
from chunk import CacheableChunk, RetrievableChunk
from compressor.methods import base as compressor_base
from encoder.lateon import LATEON_REVISION
from materialize import append_document
from materialize.colbert import compress, materializer
from materialize.colbert.representation_store import STORE_FILES
from materialize.splitter import SplitDocumentResult
from subchunk_catalog import load_subchunks


class SingleSentenceSplitter:
    def split_text(self, filename, text):
        tokens = len(text.split())
        unit = CacheableChunk(
            f"{filename}::sent_0",
            text,
            parent_doc_id=filename,
            prompt_token_count=tokens,
        )
        chunk = RetrievableChunk(
            f"{filename}::ret_0",
            text,
            [unit],
            metadata={
                "parent_doc_id": filename,
                "source_token_start": 0,
                "source_token_end": tokens,
            },
        )
        return SplitDocumentResult(chunks=[unit], retrievable_chunks=[chunk])


class FixedDenseEncoder:
    device = "cpu"

    def __init__(self, **kwargs):
        pass

    def embed_texts(self, texts):
        return torch.tensor([[1.0, 0.0]]).repeat(len(texts), 1)


class FixedLateOnEncoder:
    device = "cpu"
    dim = 4
    doc_maxlen = max_length = 32
    query_maxlen = 8
    doc_token_overhead = 1
    checkpoint = SimpleNamespace(model_revision=LATEON_REVISION)

    def __init__(self, **kwargs):
        pass

    def build_centered_windows(self, sentences, context_budget):
        return [
            SimpleNamespace(selected_indices=[index]) for index in range(len(sentences))
        ]

    def encode_document_spans(self, texts, center_spans):
        return [torch.tensor([[1.0, 0.0, 0.0, 0.0]]) for _ in texts]

    def encode_queries(self, queries):
        return [torch.tensor([[1.0, 0.0, 0.0, 0.0]]) for _ in queries]


class FixedAssignmentIndex:
    def search(self, vectors, count):
        return np.ones((len(vectors), 1)), np.zeros((len(vectors), 1), dtype=np.int64)


@pytest.fixture
def built_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_EMBED_BACKEND", "bge_small_v1_5")
    monkeypatch.setenv("CHROMA_EMBED_DEVICE", "cpu")
    monkeypatch.setenv("CHROMA_EMBED_BATCH_SIZE", "4")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setattr("vectordb.DenseTextEmbedder", FixedDenseEncoder)
    monkeypatch.setattr(materializer, "ColBERTWindowEncoder", FixedLateOnEncoder)
    monkeypatch.setattr(append_document, "ColBERTWindowEncoder", FixedLateOnEncoder)
    monkeypatch.setattr(compressor_base, "ColBERTEncoder", FixedLateOnEncoder)

    centroids = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float16)
    cutoffs = np.array([-0.5, 0.25, 0.5], dtype=np.float32)
    weights = np.array([-0.75, 0, 0.375, 0.75], dtype=np.float32)
    monkeypatch.setattr(
        compress, "_train_codec", lambda *args, **kwargs: (centroids, cutoffs, weights)
    )
    for module in (compress, append_document):
        monkeypatch.setattr(module, "_import_faiss", lambda: None)
        monkeypatch.setattr(
            module,
            "_make_faiss_index",
            lambda *args, **kwargs: (FixedAssignmentIndex(), None),
        )

    builder = CASSBuilder(
        tmp_path / "store",
        tokenizer_name="test-tokenizer",
        retrievable_chunk_size=8,
        context_budget=4,
        num_centroids=2,
        device="cpu",
    )
    monkeypatch.setattr(builder, "_splitter", lambda *args: SingleSentenceSplitter())
    artifact = builder.build([Document("Original document.", id="original")])
    return builder, artifact


def test_append_keeps_existing_rows_and_exposes_new_rows_to_retrieval(built_store):
    builder, artifact = built_store
    assert builder.add_document(Document("New document.", id="new")) == "new"

    assert load_subchunks(str(builder.root_dir / "db")) == [
        ["Original document.", 2],
        ["New document.", 2],
    ]
    assert np.load(artifact / STORE_FILES["offsets_file"]).tolist() == [0, 1, 2]
    assert json.loads((artifact / "info.json").read_text()) == {
        "num_subchunks": 2,
        "num_tokens": 2,
    }

    cass = CASS.load(builder.root_dir)
    [chunks] = cass.retrieve_batch(["question"], top_k=2)
    assert {chunk.cacheables[0].id: chunk.text for chunk in chunks} == {
        0: "Original document.",
        1: "New document.",
    }
    context = cass.retrieve_context("question", token_budget=4, retrieved=chunks)
    assert set(context.chunks) == {"Original document.", "New document."}

    with pytest.raises(ValueError, match="document ID already exists"):
        builder.add_document(Document("Duplicate.", id="new"))


def test_append_failure_reverts_database_and_files_after_inserting_chunks(
    built_store, monkeypatch
):
    builder, artifact = built_store
    db_dir = builder.root_dir / "db"
    offsets = artifact / STORE_FILES["offsets_file"]
    payload = artifact / STORE_FILES["token_records_file"]
    catalog = db_dir / "subchunks.jsonl"
    info = artifact / "info.json"
    saved = {path: path.read_bytes() for path in (catalog, payload, info)}
    saved_offsets = np.load(offsets).tolist()
    assert load_subchunks(str(db_dir)) == [["Original document.", 2]]

    write_json = append_document._write_json

    def fail_commit(path, value):
        if path == info:
            collection = chromadb.PersistentClient(path=str(db_dir)).get_collection(
                "doc_collection", embedding_function=None
            )
            assert collection.get(ids=["new::ret_0"], include=[])["ids"] == [
                "new::ret_0"
            ]
            raise OSError("injected commit failure")
        write_json(path, value)

    monkeypatch.setattr(append_document, "_write_json", fail_commit)

    with pytest.raises(OSError, match="injected commit failure"):
        builder.add_document(Document("New document.", id="new"))

    assert all(path.read_bytes() == content for path, content in saved.items())
    assert np.load(offsets).tolist() == saved_offsets
    assert not (artifact / ".append_pending.json").exists()
    assert load_subchunks(str(db_dir)) == [["Original document.", 2]]
    collection = chromadb.PersistentClient(path=str(db_dir)).get_collection(
        "doc_collection", embedding_function=None
    )
    assert collection.get(ids=["new::ret_0"], include=[])["ids"] == []
    assert collection.count() == 1

    cass = CASS.load(str(builder.root_dir))
    [chunks] = cass.retrieve_batch(["question"], top_k=1)
    assert [chunk.id for chunk in chunks] == ["original::ret_0"]
