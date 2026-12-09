"""Build and validate ColBERT subchunk representations."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from encoder import colbert as colbert_encoder
from materialize.colbert.compress import compress_colbert_window_artifact
from materialize.vectordb.sentence import (
    iter_db_cacheable_groups,
    iter_db_cacheables,
    iter_unique_db_cacheables_by_document,
)
from subchunk_catalog import (
    load_subchunks,
    pack_regions,
    pack_subchunk_range,
    unpack_regions,
)

from . import representation_store
from .region_staging import ColBERTMetadataReader, ColBERTMetadataWriter


def build_colbert_subchunks(
    output_dir: str,
    db_dir: str,
    num_centroids: int | None = None,
    model_name: str = "lightonai/LateOn",
    batch_size: int = 32,
    db_batch_size: int = 2048,
    context_budget: int = 180,
    sample_size: int | None = None,
    seed: int = 123,
    kmeans_niters: int = 4,
    batch_tokens: int = 4096,
    device: str = "cuda",
    use_gpu: bool = True,
    validation_batch_size: int = 2048,
    docs_dir: str | None = None,
    *,
    compression: str = "2bit",
    total_documents: int | None = None,
):
    """Encode and validate FP16 vectors, with optional 2-bit compression."""
    if compression not in {"2bit", "none"}:
        raise ValueError("compression must be '2bit' or 'none'")
    for name, value in (
        ("batch_size", batch_size),
        ("db_batch_size", db_batch_size),
        ("context_budget", context_budget),
        ("kmeans_niters", kmeans_niters),
        ("batch_tokens", batch_tokens),
        ("validation_batch_size", validation_batch_size),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if num_centroids is not None and num_centroids <= 1:
        raise ValueError("num_centroids must be greater than one")
    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample_size must be positive")
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {output}")
    manifest, db_reference = representation_store.build_db_manifest_reference(
        db_dir=db_dir, artifact_dir=output
    )
    _validate_sentence_db_manifest(manifest)
    subchunks = load_subchunks(str(Path(db_dir).resolve()))
    if not subchunks:
        raise ValueError("cannot materialize an empty subchunk store")
    torch.manual_seed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    intermediate = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.fp16-", dir=output.parent)
    )
    source = intermediate / "artifact"
    # Preserve a failed build/conversion for inspection. Remove our own FP16
    # intermediate only after the final compressed artifact passes validation.
    source_index = build_colbert_window_artifact(
        docs_dir=docs_dir or db_dir,
        output_dir=str(source),
        db_dir=db_dir,
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        db_batch_size=db_batch_size,
        context_budget=context_budget,
        total_documents=total_documents,
    )
    source_data = add_region_specs_to_colbert_window_data(
        source / "data", db_dir, context_budget
    )
    fp16_validation = _validate_subchunk_ids_against_db(
        source,
        source / "data",
        int(source_data["num_cacheables"]),
        db_dir,
        validation_batch_size,
    )
    if compression == "none":
        source_index["db_manifest"] = db_reference
        (source / "index.json").write_text(
            json.dumps(source_index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if output.exists():
            raise FileExistsError(f"refusing to overwrite existing artifact: {output}")
        source.rename(output)
        intermediate.rmdir()
        return {
            "output_dir": str(output),
            "num_tokens": source_data["num_tokens"],
            "embedding_dim": source_data["embedding_dim"],
            "validation": {**fp16_validation, "artifact_dir": str(output)},
        }

    summary = compress_colbert_window_artifact(
        source,
        output,
        num_centroids=num_centroids,
        sample_size=sample_size,
        seed=seed,
        kmeans_niters=kmeans_niters,
        batch_tokens=batch_tokens,
        use_gpu=use_gpu,
    )
    validation = validate_colbert_subchunk_ids_against_db(
        str(output), db_dir, batch_size=validation_batch_size
    )
    summary["validation"] = validation
    shutil.rmtree(intermediate)
    return summary


# Keep the existing default 2-bit entrypoint for Python callers.
build_compressed_colbert_subchunks = build_colbert_subchunks


@dataclass
class WindowSpec:
    """Indices of subchunks selected to be scored together."""

    selected_indices: list[int]


class ColBERTWindowEncoder(colbert_encoder.ColBERTEncoder):
    """Build region membership windows for independently encoded sentences."""

    def __init__(
        self,
        model_name: str,
        device: str,
        batch_size: int,
        max_length: int = 0,
        doc_maxlen: int | None = None,
        query_maxlen: int | None = None,
    ):
        super().__init__(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            doc_maxlen=doc_maxlen,
            query_maxlen=query_maxlen,
        )
        self.max_length = int(max_length or self.doc_maxlen)
        if self.max_length > self.doc_maxlen:
            raise ValueError(
                "CASS_CONTEXT_BUDGET cannot exceed the official ColBERT doc_maxlen: "
                f"budget={self.max_length}, doc_maxlen={self.doc_maxlen}"
            )

    @staticmethod
    def _next_window_candidate(
        state: dict[str, Any], sentence_count: int
    ) -> int | None:
        left = state["left"]
        right = state["right"]
        take_left = state["take_left"]

        if take_left and left >= 0:
            candidate_idx = left
            state["left"] = left - 1
        elif (not take_left) and right < sentence_count:
            candidate_idx = right
            state["right"] = right + 1
        elif left >= 0:
            candidate_idx = left
            state["left"] = left - 1
        elif right < sentence_count:
            candidate_idx = right
            state["right"] = right + 1
        else:
            return None

        state["take_left"] = not take_left
        return candidate_idx

    def build_centered_windows(
        self, sentences: list[str], context_budget: int
    ) -> list[WindowSpec]:
        if not sentences:
            return []

        sentence_token_counts = self.token_counts_without_specials(sentences)
        specs: list[WindowSpec | None] = [None] * len(sentences)
        states: list[dict[str, Any] | None] = []

        for center_idx, count in enumerate(sentence_token_counts):
            center_token_count = count + self.doc_token_overhead
            if center_token_count >= context_budget:
                specs[center_idx] = WindowSpec(selected_indices=[center_idx])
                states.append(None)
                continue

            states.append(
                {
                    "selected": {center_idx},
                    "left": center_idx - 1,
                    "right": center_idx + 1,
                    "token_count": center_token_count,
                    "take_left": True,
                    "active": True,
                }
            )

        while any(state is not None and state["active"] for state in states):
            for center_idx, state in enumerate(states):
                if state is None or not state["active"]:
                    continue
                candidate_idx = self._next_window_candidate(state, len(sentences))
                if candidate_idx is None:
                    state["active"] = False
                    continue
                token_count = (
                    int(state["token_count"]) + sentence_token_counts[candidate_idx]
                )
                if token_count > context_budget:
                    state["active"] = False
                    continue
                state["selected"].add(candidate_idx)
                state["token_count"] = token_count

        for center_idx, state in enumerate(states):
            if specs[center_idx] is not None:
                continue
            if state is None:
                raise RuntimeError(f"missing window state for center_idx={center_idx}")
            specs[center_idx] = WindowSpec(
                selected_indices=sorted(state["selected"]),
            )

        return [spec for spec in specs if spec is not None]


class _ColBERTArtifactWriter:
    """Batch independent sentence encoding and persist the subchunk index."""

    def __init__(
        self,
        encoder: ColBERTWindowEncoder,
        vectors_path: Path,
        metadata_path: Path,
        batch_size: int,
    ):
        self.encoder = encoder
        self.batch_size = batch_size
        self.num_docs = 0
        self.offsets: list[int] = []
        self.total_cacheables = 0
        self.total_center_tokens = 0
        self.embedding_dim: int | None = None
        self.pending_items: list[dict[str, Any]] = []
        self.vector_handle = vectors_path.open("wb")
        self.metadata_writer = ColBERTMetadataWriter(metadata_path)

    def add_document(
        self,
        cacheable_ids: list[int],
        sentences: list[str],
        region_membership_specs: list[WindowSpec],
    ) -> None:
        for cacheable_id, sentence, region_spec in zip(
            cacheable_ids, sentences, region_membership_specs, strict=True
        ):
            window_ids = [
                str(cacheable_ids[idx])
                for idx in region_spec.selected_indices
                if isinstance(idx, int) and 0 <= idx < len(cacheable_ids)
            ]
            self.pending_items.append(
                {
                    "cacheable_id": cacheable_id,
                    "sentence": sentence,
                    "window_ids": window_ids,
                }
            )
        self.num_docs += 1
        while len(self.pending_items) >= self.batch_size:
            self._flush_count(self.batch_size)

    def _flush_count(self, count: int) -> None:
        if count <= 0 or count > len(self.pending_items):
            raise ValueError(
                "flush count must be within the pending item count: "
                f"count={count}, pending={len(self.pending_items)}"
            )
        items = self.pending_items[:count]
        sentences = [item["sentence"] for item in items]
        vectors = self.encoder.encode_document_spans(
            texts=sentences,
            center_spans=[(0, len(sentence)) for sentence in sentences],
        )
        if len(vectors) != len(items):
            raise ValueError(
                "ColBERT encoder output count does not match the input count: "
                f"vectors={len(vectors)}, inputs={len(items)}"
            )
        metadata_records = []
        for item, vector in zip(items, vectors):
            if self.embedding_dim is None:
                self.embedding_dim = int(vector.shape[1])
            row_index = self.total_cacheables
            if (
                type(item["cacheable_id"]) is not int
                or item["cacheable_id"] != row_index
            ):
                raise ValueError(
                    "DB subchunk ID does not equal the next ColBERT vector row: "
                    f"id={item['cacheable_id']!r}, row={row_index}"
                )
            self.offsets.append(self.total_center_tokens)
            expected_dim = self.embedding_dim or self.encoder.dim
            if int(vector.shape[1]) != expected_dim:
                raise ValueError(
                    f"embedding dim mismatch for {item['cacheable_id']}: "
                    f"{vector.shape[1]} != {expected_dim}"
                )
            vector = vector.contiguous().to(torch.float16).cpu()
            self.vector_handle.write(vector.numpy().tobytes(order="C"))
            self.total_center_tokens += int(vector.shape[0])
            metadata_records.append(
                [
                    str(item["cacheable_id"]),
                    row_index,
                    item["window_ids"],
                ]
            )
            self.total_cacheables += 1
        self.metadata_writer.add_cacheables(metadata_records)
        del self.pending_items[:count]

    def flush(self) -> None:
        if not self.pending_items:
            return
        self._flush_count(len(self.pending_items))

    def finalize(self) -> None:
        self.flush()
        self.vector_handle.close()
        self.metadata_writer.close()

    def close(self) -> None:
        if not self.vector_handle.closed:
            self.vector_handle.close()
        self.metadata_writer.close()


def _validate_sentence_db_manifest(db_manifest: dict[str, Any]) -> None:
    splitter = db_manifest.get("splitter")
    if splitter != "sentence":
        raise ValueError(f"unsupported DB manifest splitter: {splitter!r}")


def build_colbert_window_artifact(
    docs_dir: str,
    output_dir: str,
    db_dir: str,
    model_name: str = "lightonai/LateOn",
    device: str | None = None,
    batch_size: int = 32,
    db_batch_size: int = 2048,
    context_budget: int = 0,
    *,
    total_documents: int | None = None,
) -> dict[str, Any]:
    """Encode individual sentences and build contextual candidate membership."""

    docs_path = Path(docs_dir)
    artifact_dir = Path(output_dir)
    data_dir = artifact_dir / "data"
    db_manifest, db_manifest_reference = (
        representation_store.build_db_manifest_reference(
            db_dir=db_dir, artifact_dir=artifact_dir
        )
    )
    _validate_sentence_db_manifest(db_manifest)
    artifact_dir.mkdir(parents=True, exist_ok=False)
    data_dir.mkdir()

    index_path = artifact_dir / "index.json"
    data_index_path = data_dir / "index.json"
    metadata_path = data_dir / ".build_metadata.sqlite3"

    start_time = time.perf_counter()
    region_token_budget = int(context_budget or 0)
    encoder = ColBERTWindowEncoder(
        model_name=model_name,
        device=device or ("cuda" if torch.cuda.is_available() else "cpu"),
        batch_size=batch_size,
    )
    if region_token_budget <= 0:
        region_token_budget = encoder.doc_maxlen

    vectors_file = "vectors.fp16.bin"
    offsets_file = "offsets.npy"
    writer = _ColBERTArtifactWriter(
        encoder=encoder,
        vectors_path=data_dir / vectors_file,
        metadata_path=metadata_path,
        batch_size=batch_size,
    )
    num_input_docs = 0
    try:
        for doc_id, cacheables in tqdm(
            iter_unique_db_cacheables_by_document(
                db_dir=db_dir,
                batch_size=db_batch_size,
            ),
            total=total_documents,
            desc="Generate representation payload",
            unit="doc",
        ):
            num_input_docs += 1
            if not cacheables:
                continue
            try:
                units = [cacheable.text for cacheable in cacheables]
                cacheable_ids = [cacheable.id for cacheable in cacheables]
                region_membership_specs = encoder.build_centered_windows(
                    sentences=units,
                    context_budget=region_token_budget,
                )
            except Exception as exc:
                raise ValueError(f"cannot materialize DB document {doc_id!r}") from exc

            writer.add_document(
                cacheable_ids=cacheable_ids,
                sentences=units,
                region_membership_specs=region_membership_specs,
            )
        writer.finalize()
    except BaseException:
        writer.close()
        raise

    if writer.total_cacheables != len(load_subchunks(str(Path(db_dir).resolve()))):
        raise ValueError("ColBERT output does not cover every assigned subchunk ID")
    final_offsets = np.asarray(
        writer.offsets + [writer.total_center_tokens], dtype=np.int64
    )
    np.save(data_dir / offsets_file, final_offsets)
    embedding_dim = int(writer.embedding_dim or encoder.dim)

    summary = {
        "encoder_impl": getattr(encoder, "encoder_impl", "official_colbert_checkpoint"),
        "data_dir": "data",
        "docs_dir": str(docs_path),
        "db_manifest": db_manifest_reference,
        "model_name": model_name,
        "model_revision": getattr(encoder.checkpoint, "model_revision", None),
        "checkpoint_name": model_name,
        "device": encoder.device,
        "batch_size": batch_size,
        "context_budget": region_token_budget,
        "max_sentence_len": encoder.max_length,
        "query_maxlen": encoder.query_maxlen,
        "embedding_dim": embedding_dim,
        "window_scope": "parent_document",
        "region_membership_source": "chroma.doc_collection",
        "num_docs": writer.num_docs,
        "num_input_docs": num_input_docs,
        "num_cacheables": writer.total_cacheables,
        "num_center_tokens": writer.total_center_tokens,
        "avg_center_tokens_per_cacheable": (
            writer.total_center_tokens / writer.total_cacheables
            if writer.total_cacheables
            else 0.0
        ),
        "build_time_sec": time.perf_counter() - start_time,
    }
    index_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    data_summary = {
        "embedding_dim": embedding_dim,
        "num_cacheables": writer.total_cacheables,
        "num_tokens": writer.total_center_tokens,
        "vectors_file": vectors_file,
        "offsets_file": offsets_file,
        "metadata_file": metadata_path.name,
        "region_token_budget": None,
        "region_spec_chunk_count": 0,
        "region_spec_count": 0,
        "build_time_sec": summary["build_time_sec"],
    }
    data_index_path.write_text(
        json.dumps(data_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def validate_colbert_subchunk_ids_against_db(
    artifact_dir: str,
    db_dir: str,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Require the materialized subchunk IDs to match the DB exactly."""

    artifact = representation_store.ColBERTWindowArtifact(artifact_dir)
    return _validate_subchunk_ids_against_db(
        artifact_dir,
        artifact.data.data_dir,
        artifact.data.num_cacheables,
        db_dir,
        batch_size,
    )


def _validate_subchunk_ids_against_db(
    artifact_dir: str | Path,
    data_dir: Path,
    artifact_cacheable_count: int,
    db_dir: str,
    batch_size: int,
) -> dict[str, Any]:
    temporary_file = tempfile.NamedTemporaryFile(
        prefix=".subchunk_validation_",
        suffix=".sqlite3",
        dir=data_dir,
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    temporary_file.close()
    connection = sqlite3.connect(temporary_path)
    duplicate_db_ids = 0
    total_db_occurrences = 0
    try:
        connection.execute("pragma journal_mode=off")
        connection.execute("pragma synchronous=off")
        connection.execute("create table db_ids (cacheable_id text primary key)")
        pending_ids = []
        for cacheable in iter_db_cacheables(db_dir=db_dir, batch_size=batch_size):
            total_db_occurrences += 1
            pending_ids.append((str(cacheable.id),))
            if len(pending_ids) >= batch_size:
                before = connection.total_changes
                connection.executemany(
                    "insert or ignore into db_ids (cacheable_id) values (?)",
                    pending_ids,
                )
                duplicate_db_ids += len(pending_ids) - (
                    connection.total_changes - before
                )
                pending_ids.clear()
        if pending_ids:
            before = connection.total_changes
            connection.executemany(
                "insert or ignore into db_ids (cacheable_id) values (?)",
                pending_ids,
            )
            duplicate_db_ids += len(pending_ids) - (connection.total_changes - before)
        connection.commit()
        connection.execute("create table artifact_ids (cacheable_id text primary key)")
        pending_artifact_ids = []
        for cacheable_id in range(artifact_cacheable_count):
            pending_artifact_ids.append((str(cacheable_id),))
            if len(pending_artifact_ids) >= batch_size:
                connection.executemany(
                    "insert into artifact_ids (cacheable_id) values (?)",
                    pending_artifact_ids,
                )
                pending_artifact_ids.clear()
        if pending_artifact_ids:
            connection.executemany(
                "insert into artifact_ids (cacheable_id) values (?)",
                pending_artifact_ids,
            )
        connection.commit()
        db_cacheable_count = int(
            connection.execute("select count(*) from db_ids").fetchone()[0]
        )
        missing_in_artifact_count = int(
            connection.execute(
                "select count(*) from ("
                "select cacheable_id from db_ids "
                "except select cacheable_id from artifact_ids)"
            ).fetchone()[0]
        )
        extra_in_artifact_count = int(
            connection.execute(
                "select count(*) from ("
                "select cacheable_id from artifact_ids "
                "except select cacheable_id from db_ids)"
            ).fetchone()[0]
        )
        summary = {
            "db_dir": str(db_dir),
            "artifact_dir": str(artifact_dir),
            "db_cacheable_occurrences": total_db_occurrences,
            "db_cacheable_count": db_cacheable_count,
            "artifact_cacheable_count": artifact_cacheable_count,
            "duplicate_db_ids": duplicate_db_ids,
            "missing_in_artifact_count": missing_in_artifact_count,
            "extra_in_artifact_count": extra_in_artifact_count,
        }
        if missing_in_artifact_count or extra_in_artifact_count:
            missing_examples = [
                str(row[0])
                for row in connection.execute(
                    "select cacheable_id from db_ids "
                    "except select cacheable_id from artifact_ids limit 10"
                )
            ]
            extra_examples = [
                str(row[0])
                for row in connection.execute(
                    "select cacheable_id from artifact_ids "
                    "except select cacheable_id from db_ids limit 10"
                )
            ]
            detail = {
                **summary,
                "missing_in_artifact_examples": missing_examples,
                "extra_in_artifact_examples": extra_examples,
            }
            raise ValueError(
                "ColBERT window artifact is not aligned with DB cacheables:\n"
                + json.dumps(detail, ensure_ascii=False, indent=2)
            )
        return summary
    finally:
        connection.close()
        temporary_path.unlink(missing_ok=True)


def _window_bounded_region_index_specs(
    cacheable_ids: list[str],
    window_ids_by_cacheable_id: dict[str, list[str]],
) -> list[tuple[int, tuple[int, ...]]]:
    chunk_index_by_id = {
        str(cacheable_id): idx for idx, cacheable_id in enumerate(cacheable_ids)
    }
    raw_specs: list[tuple[int, tuple[int, ...]]] = []
    for center_idx, cacheable_id in enumerate(cacheable_ids):
        window_ids = window_ids_by_cacheable_id.get(str(cacheable_id), [cacheable_id])
        selected_indices = tuple(
            sorted(
                {
                    chunk_index_by_id[str(window_id)]
                    for window_id in window_ids
                    if str(window_id) in chunk_index_by_id
                }
            )
        )
        if not selected_indices:
            continue
        raw_specs.append((center_idx, selected_indices))

    selected_sets = [selected for _, selected in raw_specs]
    final_specs = []
    seen = set()
    for center_idx, selected_indices in raw_specs:
        if selected_indices in seen:
            continue
        selected_set = set(selected_indices)
        if any(
            len(selected_indices) < len(other) and selected_set.issubset(other)
            for other in selected_sets
        ):
            continue
        seen.add(selected_indices)
        final_specs.append((center_idx, selected_indices))
    return final_specs


def add_region_specs_to_colbert_window_data(
    data_dir: str | Path,
    db_dir: str | Path,
    region_token_budget: int,
) -> dict[str, Any]:
    """Attach query-independent, retrieval-bounded region membership metadata."""

    data_path = Path(data_dir)
    index_path = data_path / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"missing ColBERT data index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("subchunk_id_layout") == "vector_row":
        if (
            index.get("region_token_budget") == int(region_token_budget)
            and int(index.get("region_spec_chunk_count", 0)) > 0
        ):
            import chromadb

            collection = chromadb.PersistentClient(path=str(db_dir)).get_collection(
                "doc_collection", embedding_function=None
            )
            common = collection.metadata or {}
            if common.get("regions_ready") is not True or common.get(
                "region_token_budget"
            ) != int(region_token_budget):
                raise ValueError(
                    "Chroma region materialization is incomplete or incompatible"
                )
            return index
        raise ValueError(
            "finalized ColBERT metadata cannot rebuild regions in place; "
            "build a new subchunk store"
        )

    source_index_path = data_path.parent / "index.json"
    source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    context_budget = source_index.get(
        "context_budget", source_index.get("window_token_budget")
    )
    if not isinstance(context_budget, int) or isinstance(context_budget, bool):
        raise ValueError("ColBERT artifact requires an integer context_budget")
    if int(region_token_budget) != context_budget:
        raise ValueError(
            "region token budget must match the artifact window token budget: "
            f"region={region_token_budget}, window={context_budget}"
        )

    start_time = time.perf_counter()
    chunk_count = 0
    region_count = 0
    metadata_file = index.get("metadata_file")
    if not isinstance(metadata_file, str) or not metadata_file:
        raise ValueError("ColBERT data requires a metadata_file")
    metadata_path = data_path / metadata_file
    import chromadb

    collection = chromadb.PersistentClient(path=str(db_dir)).get_collection(
        "doc_collection", embedding_function=None
    )
    common_metadata = dict(collection.metadata or {})
    collection.modify(metadata={**common_metadata, "regions_ready": False})
    metadata_reader = ColBERTMetadataReader(metadata_path)
    metadata_writer = ColBERTMetadataWriter(metadata_path, create=False)
    metadata_writer.clear_regions()
    pending_groups = []

    def flush_groups() -> None:
        nonlocal chunk_count, region_count
        if not pending_groups:
            return
        unique_ids = list(
            dict.fromkeys(
                cacheable.id
                for _, cacheables in pending_groups
                for cacheable in cacheables
            )
        )
        windows = metadata_reader.window_ids_for_cacheable_ids(unique_ids)
        windows_by_id = dict(zip((str(row) for row in unique_ids), windows))
        region_records = []
        for chunk_id, cacheables in pending_groups:
            cacheable_ids = [cacheable.id for cacheable in cacheables]
            specs = _window_bounded_region_index_specs(
                cacheable_ids=cacheable_ids,
                window_ids_by_cacheable_id=windows_by_id,
            )
            region_records.append((str(chunk_id), cacheable_ids, specs))
            chunk_count += 1
            region_count += len(specs)
        metadata_writer.replace_regions(region_records)
        pending_groups.clear()

    try:
        for chunk_id, chunk_cacheables in iter_db_cacheable_groups(db_dir):
            filtered = [cacheable for cacheable in chunk_cacheables if cacheable.text]
            if not filtered:
                continue
            pending_groups.append((str(chunk_id), filtered))
            if len(pending_groups) >= 2048:
                flush_groups()
        flush_groups()
    finally:
        metadata_reader.close()
        metadata_writer.close()

    index["region_token_budget"] = int(region_token_budget)
    index["region_spec_chunk_count"] = chunk_count
    index["region_spec_count"] = region_count
    index["region_spec_build_time_sec"] = time.perf_counter() - start_time
    index["region_spec_reuse_mode"] = "document_window_bound"
    export_reader = ColBERTMetadataReader(metadata_path)
    chunk_ids, metadatas = [], []
    try:
        for chunk_id, payload in export_reader.iter_region_payloads():
            ids = [int(row) for row in payload["cacheable_ids"]]
            metadata = pack_regions(payload["specs"])
            metadata.update(pack_subchunk_range(ids))
            unpack_regions(metadata, ids)
            chunk_ids.append(chunk_id)
            metadatas.append(metadata)
            if len(chunk_ids) >= 2048:
                collection.update(ids=chunk_ids, metadatas=metadatas)
                chunk_ids, metadatas = [], []
        if chunk_ids:
            collection.update(ids=chunk_ids, metadatas=metadatas)
    finally:
        export_reader.close()
    index["subchunk_id_layout"] = "vector_row"
    index.pop("format", None)
    index.pop("source_format", None)
    index.pop("metadata_file", None)
    index.pop("region_spec_validation_mismatch_count", None)
    index.pop("region_spec_tokenizer", None)
    index.pop("region_spec_doc_token_overhead", None)
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    collection.modify(
        metadata={
            **common_metadata,
            "regions_ready": True,
            "region_token_budget": int(region_token_budget),
        }
    )
    metadata_path.unlink()
    return index
