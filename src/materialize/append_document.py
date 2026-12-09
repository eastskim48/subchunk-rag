"""Append one prepared document to a CASS store and its Chroma collection."""

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import chromadb
import numpy as np
from npy_append_array import ensure_appendable

from chunk import CacheableChunk, RetrievableChunk
from encoder.lateon import LATEON_MODEL, LATEON_REVISION
from materialize.colbert.compress import (
    _import_faiss,
    _make_faiss_index,
    encode_2bit_records,
)
from materialize.colbert.materializer import (
    ColBERTWindowEncoder,
    _window_bounded_region_index_specs,
)
from materialize.colbert.representation_store import (
    STORE_FILES,
    colbert_2bit_token_record_dtype,
    load_subchunk_offsets,
    read_referenced_db_manifest,
)
from materialize.subchunk_offsets import append_subchunk_offsets
from subchunk_catalog import (
    SUBCHUNKS_FILE,
    load_subchunks,
    pack_regions,
    pack_subchunk_range,
)
from vectordb import ChromaDB


def _write_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _sync(handle) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _recover_pending(root: Path, catalog: Path, db: ChromaDB) -> None:
    journal = root / ".append_pending.json"
    if not journal.exists():
        return
    state = json.loads(journal.read_text())
    info = json.loads((root / "info.json").read_text())
    if info == state["before"]:
        existing_ids = db.db.get(ids=state["chunk_ids"], include=[])["ids"]
        if existing_ids:
            db.db.delete(ids=existing_ids)
        for path, size, header in (
            (catalog, state["catalog_bytes"], b""),
            (
                root / STORE_FILES["token_records_file"],
                state["payload_bytes"],
                b"",
            ),
            (
                root / STORE_FILES["offsets_file"],
                state["offset_bytes"],
                bytes.fromhex(state["offset_header"]),
            ),
        ):
            with path.open("r+b") as handle:
                handle.write(header)
                handle.truncate(size)
                _sync(handle)
    elif info != state["after"]:
        raise ValueError("pending document update does not match info.json")
    load_subchunks.cache_clear()
    journal.unlink()


@contextmanager
def _append_lock(root: Path, db: ChromaDB):
    catalog = Path(db.db_dir) / SUBCHUNKS_FILE
    if not (root / "config.json").is_file() or not (root / "info.json").is_file():
        raise ValueError("document insertion requires config.json and info.json")
    with (root / ".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = json.loads((root / "config.json").read_text())
        if (
            root / config["db_manifest"]["path"]
        ).resolve().parent != catalog.parent.resolve():
            raise ValueError("Chroma DB does not match the configured artifact DB")
        _recover_pending(root, catalog, db)
        yield config


def _append_prepared(
    root: Path,
    db: ChromaDB,
    subchunks: list[CacheableChunk],
    chunks: list[RetrievableChunk],
    config: dict,
    *,
    device: str,
    batch_size: int,
) -> dict:
    catalog = Path(db.db_dir) / SUBCHUNKS_FILE
    if (
        config["model_name"] != LATEON_MODEL
        or config.get("model_revision") != LATEON_REVISION
    ):
        raise ValueError("document insertion requires the configured LateOn revision")
    if not subchunks or not chunks or batch_size <= 0:
        raise ValueError(
            "document insertion requires subchunks, chunks and a positive batch size"
        )
    parent = chunks[0].metadata.get("parent_doc_id")
    chunk_ids = [chunk.id for chunk in chunks]
    if not parent or any(
        chunk.metadata.get("parent_doc_id") != parent for chunk in chunks
    ):
        raise ValueError("all chunks must belong to one new source document")
    if (
        len(set(chunk_ids)) != len(chunk_ids)
        or db.db.get(ids=chunk_ids, include=[])["ids"]
        or db.db.get(where={"parent_doc_id": parent}, limit=1, include=[])["ids"]
    ):
        raise ValueError("document or retrieval chunk ID already exists")
    manifest = read_referenced_db_manifest(
        artifact_dir=root, reference=config["db_manifest"]
    )
    collection = chromadb.PersistentClient(path=db.db_dir).get_collection(
        "doc_collection", embedding_function=None
    )
    common = collection.metadata or {}
    if (
        common.get("regions_ready") is not True
        or common.get("region_token_budget") != config["context_budget"]
    ):
        raise ValueError("Chroma region metadata does not match context_budget")
    if manifest.get("splitter") != "sentence":
        raise ValueError("document insertion requires sentence subchunks")

    info = json.loads((root / "info.json").read_text())
    start = info["num_subchunks"]
    num_tokens = info["num_tokens"]
    payload = root / STORE_FILES["token_records_file"]
    offsets = root / STORE_FILES["offsets_file"]
    load_subchunk_offsets(offsets, start, num_tokens)
    embedding_dim = config["embedding_dim"]
    if type(embedding_dim) is not int or embedding_dim <= 0 or embedding_dim % 4:
        raise ValueError("embedding_dim must be a positive multiple of four")
    payload_bytes = payload.stat().st_size
    if (
        payload_bytes
        != num_tokens * colbert_2bit_token_record_dtype(embedding_dim).itemsize
    ):
        raise ValueError("vector file size does not match info.json")
    units_by_id = {}
    for i, unit in enumerate(subchunks, start):
        if (
            unit.id in units_by_id
            or not isinstance(unit.text, str)
            or not unit.text
            or type(unit.prompt_token_count) is not int
            or unit.prompt_token_count < 0
        ):
            raise ValueError(
                "subchunks must have unique IDs, text and valid token counts"
            )
        stored = unit.clone()
        stored.id = i
        stored.sentence_ids = [i]
        stored.parent_doc_id = parent
        units_by_id[unit.id] = stored

    encoder = ColBERTWindowEncoder(
        model_name=config["model_name"],
        device=device,
        batch_size=batch_size,
        doc_maxlen=config["max_sentence_len"],
        query_maxlen=config["query_maxlen"],
    )
    if (
        encoder.dim != config["embedding_dim"]
        or encoder.checkpoint.model_revision != config["model_revision"]
    ):
        raise ValueError("encoder does not match the existing representation store")
    texts = [unit.text for unit in subchunks]
    windows = encoder.build_centered_windows(texts, config["context_budget"])
    window_ids = {
        str(start + i): [str(start + j) for j in spec.selected_indices]
        for i, spec in enumerate(windows)
    }
    prepared = []
    covered = set()
    for chunk in chunks:
        new_chunk = chunk.clone()
        if any(
            unit.id not in units_by_id or unit.text != units_by_id[unit.id].text
            for unit in chunk.cacheables
        ):
            raise ValueError("retrieval chunk contains unmatched subchunks")
        new_chunk.cacheables = [units_by_id[unit.id] for unit in chunk.cacheables]
        ids = [unit.id for unit in new_chunk.cacheables]
        covered.update(ids)
        new_chunk.metadata.update(pack_subchunk_range(ids))
        new_chunk.metadata.update(
            pack_regions(
                _window_bounded_region_index_specs(
                    cacheable_ids=ids, window_ids_by_cacheable_id=window_ids
                )
            )
        )
        prepared.append(new_chunk)
    if covered != set(range(start, start + len(subchunks))):
        raise ValueError("retrieval chunks must cover all inserted subchunks")

    vectors = encoder.encode_document_spans(texts, [(0, len(text)) for text in texts])
    token_counts = [len(vector) for vector in vectors]
    if len(token_counts) != len(subchunks):
        raise ValueError("encoder output does not match the inserted subchunks")
    after = {
        "num_subchunks": start + len(subchunks),
        "num_tokens": num_tokens + sum(token_counts),
    }
    num_centroids = config["num_centroids"]
    if type(num_centroids) is not int or num_centroids <= 1:
        raise ValueError("2-bit storage requires at least two centroids")
    centroid_path = root / STORE_FILES["centroids_file"]
    if (
        centroid_path.stat().st_size
        != num_centroids * embedding_dim * np.dtype(np.float16).itemsize
    ):
        raise ValueError("centroid file size does not match config.json")
    centroids = (
        np.fromfile(centroid_path, dtype=np.float16)
        .reshape(num_centroids, embedding_dim)
        .astype(np.float32)
    )
    weights = np.load(root / STORE_FILES["bucket_weights_file"], allow_pickle=False)
    if weights.shape != (4,):
        raise ValueError("2-bit bucket weights must contain exactly four values")
    cutoffs = np.load(root / STORE_FILES["bucket_cutoffs_file"], allow_pickle=False)
    if cutoffs.shape != (3,) or not np.all(np.diff(cutoffs) >= 0):
        raise ValueError("invalid stored 2-bit quantization cutoffs")
    assignment, _ = _make_faiss_index(_import_faiss(), centroids, use_gpu=False)
    with catalog.open("rb") as handle:
        catalog_bytes = handle.seek(0, os.SEEK_END)
        if catalog_bytes:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                raise ValueError("JSON Lines catalog must end with a newline")
    ensure_appendable(offsets)
    offset_map = np.load(offsets, mmap_mode="r", allow_pickle=False)
    with offsets.open("rb") as handle:
        header = handle.read(offset_map.offset)
    journal = root / ".append_pending.json"
    _write_json(
        journal,
        {
            "before": info,
            "after": after,
            "catalog_bytes": catalog_bytes,
            "payload_bytes": payload_bytes,
            "offset_bytes": offsets.stat().st_size,
            "offset_header": header.hex(),
            "chunk_ids": chunk_ids,
        },
    )
    try:
        with catalog.open("a", encoding="utf-8", newline="\n") as handle:
            for unit in subchunks:
                handle.write(
                    json.dumps(
                        [unit.text, unit.prompt_token_count],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            _sync(handle)
        with payload.open("ab") as handle:
            for vector in vectors:
                if len(vector):
                    records = encode_2bit_records(
                        vector.numpy(), assignment, centroids, cutoffs, weights
                    )
                    handle.write(records.tobytes())
            _sync(handle)
        if append_subchunk_offsets(offsets, token_counts) != after["num_tokens"]:
            raise ValueError("appended offsets do not match the token count")
        with offsets.open("r+b") as handle:
            _sync(handle)
        db.store(prepared)
        _write_json(root / "info.json", after)
    finally:
        _recover_pending(root, catalog, db)
    return after
