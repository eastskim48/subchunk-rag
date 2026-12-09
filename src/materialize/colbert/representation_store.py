"""Open the ColBERT representation store and its linked search index metadata.

General DB manifest persistence belongs to ``materialize.vectordb.manifest``. This
module owns the ColBERT-specific reference from an artifact to that manifest,
as well as access to the stored vectors and the region metadata on search results.
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from materialize.vectordb.manifest import (
    DB_BUILD_MANIFEST_FILENAME,
    db_build_manifest_sha256,
    read_db_build_manifest,
)
from subchunk_catalog import load_subchunks, unpack_regions, validate_row

STORE_FILES = {
    "offsets_file": "data/offsets.npy",
    "token_records_file": "data/repr_payload.bin",
    "centroids_file": "comp/centroids.fp16.bin",
    "bucket_cutoffs_file": "comp/bucket_cutoffs.float32.npy",
    "bucket_weights_file": "comp/bucket_weights.float32.npy",
}
LEGACY_DATA_FILES = {key: Path(path).name for key, path in STORE_FILES.items()}
LEGACY_DATA_FILES["token_records_file"] = "token_records.bin"


def store_metadata(index: dict, data_index: dict) -> tuple[dict, dict]:
    """Extract fixed configuration and committed counts from build metadata."""
    index = dict(index)
    validate_sentence_encoding(index)
    normalize_length_fields(index)
    if data_index.get("subchunk_id_layout") != "vector_row":
        raise ValueError("expected subchunk IDs equal to vector rows")
    budget = index.get("context_budget", index.get("window_token_budget"))
    if budget != data_index.get("region_token_budget"):
        raise ValueError("region budget does not match the configured context budget")
    config = {
        "db_manifest": {"path": index["db_manifest"]["path"]},
        "model_name": index.get("model_name") or index["checkpoint_name"],
        "model_revision": index.get("model_revision"),
        "max_sentence_len": index.get(
            "max_sentence_len", index.get("official_doc_maxlen")
        ),
        "query_maxlen": index["query_maxlen"],
        "context_budget": budget,
        "embedding_dim": data_index["embedding_dim"],
        "num_centroids": data_index["num_centroids"],
    }
    info = {
        "num_subchunks": data_index["num_cacheables"],
        "num_tokens": data_index["num_tokens"],
    }
    return config, info


def read_store_metadata(artifact_dir: Path) -> tuple[dict, dict]:
    config_path = artifact_dir / "config.json"
    info_path = artifact_dir / "info.json"
    if config_path.exists() or info_path.exists():
        return json.loads(config_path.read_text()), json.loads(info_path.read_text())
    index = json.loads((artifact_dir / "index.json").read_text())
    data_index = json.loads((artifact_dir / "data/index.json").read_text())
    if index.get("data_dir") != "data" or any(
        data_index.get(key) != filename for key, filename in LEGACY_DATA_FILES.items()
    ):
        raise ValueError("expected the standard single-file 2-bit data layout")
    return store_metadata(index, data_index)


def normalize_length_fields(artifact_index: dict[str, Any]) -> None:
    """Read legacy length keys under the current names."""
    for legacy, current in (
        ("sentence_encoding_max_length", "max_sentence_len"),
        ("official_query_maxlen", "query_maxlen"),
    ):
        if legacy in artifact_index:
            artifact_index.setdefault(current, artifact_index.pop(legacy))


def validate_sentence_encoding(artifact_index: dict[str, Any]) -> None:
    """Reject legacy stores with incompatible document encoding settings."""
    if artifact_index.get("center_unit", "subchunk_only") != "subchunk_only":
        raise ValueError("artifact must use sentence-only encoding; rebuild it")
    if artifact_index.get("mask_punctuation", True) is not True:
        raise ValueError(
            "artifact must exclude document punctuation vectors; rebuild it"
        )


def colbert_2bit_token_record_dtype(embedding_dim: int) -> np.dtype:
    """Return the fixed-width interleaved record dtype for one document token."""

    residual_bytes = embedding_dim // 4
    return np.dtype(
        {
            "names": ["code", "residuals", "norm"],
            "formats": ["<i4", ("u1", (residual_bytes,)), "<f4"],
            "offsets": [0, 4, 4 + residual_bytes],
            "itemsize": 8 + residual_bytes,
        }
    )


def build_db_manifest_reference(
    *, db_dir: str | Path, artifact_dir: str | Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the path-and-hash reference stored in a ColBERT artifact index."""
    db_path = Path(db_dir)
    manifest = read_db_build_manifest(db_path)
    if manifest is None:
        raise FileNotFoundError(
            f"missing DB build manifest: {db_path / DB_BUILD_MANIFEST_FILENAME}"
        )
    manifest_path = db_path / DB_BUILD_MANIFEST_FILENAME
    reference = {
        "path": os.path.relpath(manifest_path, start=Path(artifact_dir)),
        "sha256": db_build_manifest_sha256(db_path),
    }
    return manifest, reference


def read_referenced_db_manifest(
    *, artifact_dir: str | Path, reference: dict[str, Any]
) -> dict[str, Any]:
    """Load the DB manifest referenced by a ColBERT artifact."""
    relative_path = reference.get("path")
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("ColBERT artifact DB manifest reference requires a path")
    manifest_path = Path(artifact_dir) / relative_path
    manifest = read_db_build_manifest(manifest_path.parent)
    if manifest is None:
        raise FileNotFoundError(
            f"missing referenced DB build manifest: {manifest_path}"
        )
    return manifest


def load_subchunk_offsets(path: Path, num_subchunks: int, num_tokens: int) -> np.memmap:
    if any(
        type(count) is not int or count < 0 for count in (num_subchunks, num_tokens)
    ):
        raise ValueError("store counts must be nonnegative integers")
    offsets = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        offsets.ndim != 1
        or offsets.dtype.kind != "i"
        or offsets.dtype.itemsize != 8
        or len(offsets) != num_subchunks + 1
        or offsets[0] != 0
        or offsets[-1] != num_tokens
        or path.stat().st_size != offsets.offset + offsets.nbytes
    ):
        raise ValueError("offsets do not match the subchunk/vector counts")
    return offsets


class ColBERTWindowData:
    """Memory-mapped embeddings addressed directly by integer subchunk IDs."""

    def __init__(self, data_dir: str | Path, config: dict, info: dict):
        self.data_dir = Path(data_dir)
        root = self.data_dir.parent
        self.files = {key: root / path for key, path in STORE_FILES.items()}
        if (
            not self.files["token_records_file"].exists()
            and not (root / "comp").exists()
        ):
            self.files = {
                key: self.data_dir / name for key, name in LEGACY_DATA_FILES.items()
            }
        self.embedding_dim = int(config["embedding_dim"])
        self.num_tokens = info["num_tokens"]
        self.num_cacheables = info["num_subchunks"]
        self.offsets = load_subchunk_offsets(
            self.files["offsets_file"],
            self.num_cacheables,
            self.num_tokens,
        )
        self.num_centroids = int(config["num_centroids"])
        self._initialize_residual_storage()

    def _initialize_residual_storage(self) -> None:
        if self.embedding_dim <= 0 or self.embedding_dim % 4 != 0:
            raise ValueError(
                "2-bit ColBERT data requires embedding_dim divisible by four"
            )
        num_centroids = self.num_centroids
        if num_centroids <= 1:
            raise ValueError("residual ColBERT data requires num_centroids > 1")
        centroids_path = self.files["centroids_file"]
        weights_path = self.files["bucket_weights_file"]
        expected_sizes = {
            centroids_path: (
                num_centroids * self.embedding_dim * np.dtype(np.float16).itemsize
            ),
        }
        record_dtype = colbert_2bit_token_record_dtype(self.embedding_dim)
        records_path = self.files["token_records_file"]
        expected_sizes[records_path] = self.num_tokens * record_dtype.itemsize
        for path, expected_size in expected_sizes.items():
            actual_size = path.stat().st_size
            if actual_size != expected_size:
                raise ValueError(
                    "ColBERT residual file size mismatch: "
                    f"path={path}, actual={actual_size}, expected={expected_size}"
                )
        self.token_records = np.memmap(
            records_path,
            dtype=record_dtype,
            mode="r",
            shape=(self.num_tokens,),
        )
        self.codes = self.token_records["code"]
        self.residuals = self.token_records["residuals"]
        self.token_norms = self.token_records["norm"]
        centroids = np.memmap(
            centroids_path,
            dtype=np.float16,
            mode="r",
            shape=(num_centroids, self.embedding_dim),
        )
        # ColBERTv2 reconstruction repeatedly addresses the shared centroid
        # table, so materialize it once instead of converting the full table
        # for every encoding-unit lookup.
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.bucket_weights = np.load(weights_path, mmap_mode="r")
        if self.bucket_weights.shape != (4,):
            raise ValueError(
                "2-bit ColBERT bucket weights must contain exactly four values"
            )
        self.empty = torch.empty((0, self.embedding_dim), dtype=torch.float32)

    def _vectors_for_row(self, start: int, end: int) -> torch.Tensor:
        from materialize.colbert.compress import decompress_2bit_rows

        return decompress_2bit_rows(
            codes=np.asarray(self.codes[start:end]),
            packed_residuals=np.asarray(self.residuals[start:end]),
            centroids=np.asarray(self.centroids),
            bucket_weights=np.asarray(self.bucket_weights),
            token_norms=np.asarray(self.token_norms[start:end]),
        )

    def row_for_id(self, subchunk_id):
        if subchunk_id is None:
            return None
        return validate_row(subchunk_id, self.num_cacheables)

    def vectors_for_cacheable_ids(
        self, cacheable_ids, *, batch_decode: bool = False
    ) -> list[torch.Tensor]:
        vectors = [self.empty] * len(cacheable_ids)
        resolved_rows = []
        for output_idx, cacheable_id in enumerate(cacheable_ids):
            row = self.row_for_id(cacheable_id) if cacheable_id is not None else None
            if row is None:
                continue
            start = int(self.offsets[row])
            end = int(self.offsets[row + 1])
            if end > start:
                resolved_rows.append((output_idx, start, end))

        if batch_decode and resolved_rows:
            from materialize.colbert.compress import decompress_2bit_rows

            ranges = []
            for _, start, end in resolved_rows:
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((start, end))

            def gather(values):
                if len(ranges) == 1:
                    start, end = ranges[0]
                    return np.asarray(values[start:end])
                return np.concatenate([values[start:end] for start, end in ranges])

            codes = gather(self.codes)
            residuals = gather(self.residuals)
            norms = gather(self.token_norms)
            combined = decompress_2bit_rows(
                codes=codes,
                packed_residuals=residuals,
                centroids=self.centroids,
                bucket_weights=self.bucket_weights,
                token_norms=norms,
            )
            relative_start = 0
            for output_idx, start, end in resolved_rows:
                length = end - start
                vectors[output_idx] = combined[relative_start : relative_start + length]
                relative_start += length
            return vectors

        group_start_idx = 0
        while group_start_idx < len(resolved_rows):
            group_end_idx = group_start_idx + 1
            group_start = resolved_rows[group_start_idx][1]
            group_end = resolved_rows[group_start_idx][2]
            while (
                group_end_idx < len(resolved_rows)
                and resolved_rows[group_end_idx][1] == group_end
            ):
                group_end = resolved_rows[group_end_idx][2]
                group_end_idx += 1

            group_rows = resolved_rows[group_start_idx:group_end_idx]
            combined = self._vectors_for_row(group_start, group_end)
            relative_start = 0
            for output_idx, start, end in group_rows:
                row_length = end - start
                vectors[output_idx] = combined[
                    relative_start : relative_start + row_length
                ]
                relative_start += row_length

            group_start_idx = group_end_idx
        return vectors


class ColBERTWindowArtifact:
    """Open the representation store and resolve metadata from search results."""

    def __init__(self, artifact_dir: str | Path):
        self.artifact_dir = Path(artifact_dir)
        self.config, self.info = read_store_metadata(self.artifact_dir)
        self.db_manifest_reference = self.config["db_manifest"]
        self.db_manifest = read_referenced_db_manifest(
            artifact_dir=self.artifact_dir,
            reference=self.db_manifest_reference,
        )
        # Retrieval windows can repeat the same ordered cacheable list across
        # queries, so keep the already-created tensor views for reuse.
        self.retrievable_vectors_cache: dict[
            tuple[str, tuple[str | None, ...]], list[torch.Tensor]
        ] = {}
        self.region_token_budget = self.config["context_budget"]
        if type(self.region_token_budget) is not int or self.region_token_budget <= 0:
            raise ValueError("context_budget must be a positive integer")
        self.data = ColBERTWindowData(
            self.artifact_dir / "data", self.config, self.info
        )
        self.db_dir = (
            (self.artifact_dir / self.db_manifest_reference["path"]).resolve().parent
        )
        if len(load_subchunks(str(self.db_dir))) != self.info["num_subchunks"]:
            # A different writer process may have committed since the last load.
            load_subchunks.cache_clear()
            if len(load_subchunks(str(self.db_dir))) != self.info["num_subchunks"]:
                raise ValueError(
                    "subchunk list does not match ColBERT vector row count"
                )

    def validate_db_manifest(self, db_dir: str | Path) -> None:
        referenced_path = (
            self.artifact_dir / self.db_manifest_reference["path"]
        ).resolve()
        runtime_path = (Path(db_dir) / DB_BUILD_MANIFEST_FILENAME).resolve()
        if runtime_path != referenced_path:
            raise ValueError(
                "runtime DB manifest path does not match ColBERT artifact reference: "
                f"artifact={referenced_path}, runtime={runtime_path}"
            )

    def vectors_for_doc(self, doc) -> list[torch.Tensor]:
        cacheable_ids = tuple(
            getattr(cacheable, "id", None)
            for cacheable in getattr(doc, "cacheables", []) or []
        )
        cache_key = (str(getattr(doc, "id", "")), cacheable_ids)
        cached = self.retrievable_vectors_cache.get(cache_key)
        if cached is not None:
            return cached
        vectors = self.data.vectors_for_cacheable_ids(cacheable_ids)
        self.retrievable_vectors_cache[cache_key] = vectors
        return vectors

    def prefetch_docs(self, docs) -> None:
        """Decode requested 2-bit rows together, preserving each document's order."""
        pending = {}
        for doc in docs:
            cacheables = getattr(doc, "cacheables", []) or []
            if not any(cacheable.text for cacheable in cacheables):
                continue
            ids = tuple(getattr(cacheable, "id", None) for cacheable in cacheables)
            key = (str(getattr(doc, "id", "")), ids)
            if key not in self.retrievable_vectors_cache:
                pending[key] = ids
        if not pending:
            return
        vectors = self.data.vectors_for_cacheable_ids(
            [cid for ids in pending.values() for cid in ids], batch_decode=True
        )
        offset = 0
        for key, ids in pending.items():
            self.retrievable_vectors_cache[key] = vectors[offset : offset + len(ids)]
            offset += len(ids)

    def region_specs_for_doc(self, doc, token_budget: int):
        if self.region_token_budget != int(token_budget):
            raise ValueError(
                "runtime region budget does not match ColBERT artifact: "
                f"runtime={token_budget}, artifact={self.region_token_budget}"
            )
        cacheable_ids = [cacheable.id for cacheable in doc.cacheables if cacheable.text]
        return unpack_regions(doc.metadata, cacheable_ids)
