"""Compress and restore ColBERT token vectors with 2-bit residuals."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from . import representation_store

RESIDUAL_NBITS = 2

_UNPACK_2BIT_LUT = np.asarray(
    [
        [
            ((byte >> shift) & 1) | (((byte >> (shift - 1)) & 1) << 1)
            for shift in (7, 5, 3, 1)
        ]
        for byte in range(256)
    ],
    dtype=np.uint8,
)
_DECODE_SCRATCH = threading.local()


def _packed_residual_values_into_buffer(packed, embedding_dim, bucket_weights):
    """Map each packed byte directly to four FP32 residuals."""
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.ndim != 2:
        raise ValueError("packed residuals must be rank 2")
    if embedding_dim <= 0 or embedding_dim % 4:
        raise ValueError("embedding_dim must be positive and divisible by four")
    if packed.shape[1] != embedding_dim // 4:
        raise ValueError("packed residual width must match embedding_dim")
    weights_key = bucket_weights.tobytes()
    if getattr(_DECODE_SCRATCH, "weights_key", None) != weights_key:
        _DECODE_SCRATCH.float_lut = bucket_weights[_UNPACK_2BIT_LUT]
        _DECODE_SCRATCH.weights_key = weights_key
    size = packed.size * 4
    buffer = getattr(_DECODE_SCRATCH, "residuals", None)
    if buffer is None or buffer.size < size:
        buffer = np.empty(size, dtype=np.float32)
        _DECODE_SCRATCH.residuals = buffer
    values = buffer[:size].reshape(*packed.shape, 4)
    # uint8 guarantees valid indices into the 256-row table.
    np.take(_DECODE_SCRATCH.float_lut, packed, axis=0, out=values, mode="clip")
    return values.reshape(packed.shape[0], embedding_dim)


def _default_num_centroids(num_tokens: int) -> int:
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    requested = int(2 ** np.floor(np.log2(16 * np.sqrt(num_tokens))))
    return min(requested, num_tokens)


def _import_faiss():
    try:
        import faiss
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "2-bit ColBERT residual conversion requires FAISS, which is not "
            "installed. Install a FAISS build compatible with this environment "
            "before running the conversion entrypoint."
        ) from exc
    return faiss


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, np.finfo(np.float32).eps)


def _normalize_rows_inplace(values: np.ndarray, token_norms: np.ndarray) -> np.ndarray:
    """Normalize a writable float32 row matrix without another row matrix."""

    if values.dtype != np.float32 or not values.flags.writeable:
        raise ValueError("in-place normalization requires writable float32 values")
    token_norms = np.asarray(token_norms, dtype=np.float32)
    if token_norms.shape != (values.shape[0],):
        raise ValueError("stored token norms must match the decoded row count")
    if not np.isfinite(token_norms).all() or np.any(token_norms <= 0):
        raise ValueError("stored token norms must be finite and positive")
    np.divide(values, token_norms[:, None], out=values)
    return values


def pack_2bit_values(values: np.ndarray) -> np.ndarray:
    """Pack four 2-bit values per byte in official ResidualCodec bit order."""

    values = np.asarray(values, dtype=np.uint8)
    if values.ndim != 2:
        raise ValueError(f"2-bit values must be rank 2, got shape={values.shape}")
    if values.shape[1] % 4 != 0:
        raise ValueError(
            "2-bit value width must be divisible by four, "
            f"got width={values.shape[1]}"
        )
    if values.size and int(values.max()) > 3:
        raise ValueError("2-bit values must be in [0, 3]")
    bits = np.stack((values & 1, (values >> 1) & 1), axis=-1)
    return np.packbits(bits.reshape(values.shape[0], -1), axis=1)


def decompress_2bit_rows(
    codes: np.ndarray,
    packed_residuals: np.ndarray,
    centroids: np.ndarray,
    bucket_weights: np.ndarray,
    token_norms: np.ndarray,
) -> torch.Tensor:
    """Reconstruct and normalize selected ColBERT token vectors on CPU."""

    codes = np.asarray(codes, dtype=np.int64)
    if codes.ndim != 1:
        raise ValueError(f"centroid codes must be rank 1, got shape={codes.shape}")
    centroids = np.asarray(centroids, dtype=np.float32)
    bucket_weights = np.asarray(bucket_weights, dtype=np.float32)
    if centroids.ndim != 2:
        raise ValueError(f"centroids must be rank 2, got shape={centroids.shape}")
    if bucket_weights.shape != (4,):
        raise ValueError(
            f"2-bit bucket weights must have shape (4,), got {bucket_weights.shape}"
        )
    if codes.size and (int(codes.min()) < 0 or int(codes.max()) >= len(centroids)):
        raise ValueError("centroid code is outside the stored centroid table")
    reconstructed = centroids[codes]
    np.add(
        reconstructed,
        _packed_residual_values_into_buffer(
            packed_residuals, centroids.shape[1], bucket_weights
        ),
        out=reconstructed,
    )
    return torch.from_numpy(_normalize_rows_inplace(reconstructed, token_norms))


def encode_2bit_records(
    batch, assignment_index, centroids, bucket_cutoffs, bucket_weights
):
    record_dtype = representation_store.colbert_2bit_token_record_dtype(batch.shape[1])
    batch_float = np.asarray(batch, dtype=np.float32)
    _, codes = assignment_index.search(batch_float, 1)
    codes = np.asarray(codes[:, 0], dtype=np.int32)
    residuals = batch_float - centroids[codes].astype(np.float32)
    quantized = np.searchsorted(bucket_cutoffs, residuals, side="left").astype(np.uint8)
    packed = pack_2bit_values(quantized)
    reconstructed = centroids[codes].astype(np.float32)
    np.add(
        reconstructed,
        bucket_weights[quantized],
        out=reconstructed,
    )
    token_norms = np.linalg.norm(reconstructed, axis=1, keepdims=False).astype(
        np.float32, copy=False
    )
    np.maximum(token_norms, np.finfo(np.float32).eps, out=token_norms)
    records = np.empty(len(batch), dtype=record_dtype)
    records["code"] = codes
    records["residuals"] = packed
    records["norm"] = token_norms
    return records


def _make_faiss_index(faiss, centroids: np.ndarray, use_gpu: bool):
    index = faiss.IndexFlatIP(int(centroids.shape[1]))
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    if not use_gpu:
        return index, None
    if not hasattr(faiss, "StandardGpuResources"):
        raise RuntimeError(
            "GPU residual compression requires a GPU-enabled FAISS build"
        )
    resources = faiss.StandardGpuResources()
    return faiss.index_cpu_to_gpu(resources, 0, index), resources


def _train_codec(
    vectors: np.memmap,
    *,
    num_centroids: int,
    sample_size: int,
    seed: int,
    kmeans_niters: int,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    faiss = _import_faiss()
    if use_gpu and not hasattr(faiss, "StandardGpuResources"):
        raise RuntimeError(
            "GPU residual compression requires a GPU-enabled FAISS build"
        )
    num_tokens, _ = vectors.shape
    if not 1 < num_centroids <= num_tokens:
        raise ValueError(
            "num_centroids must satisfy 1 < num_centroids <= num_tokens, "
            f"got centroids={num_centroids}, tokens={num_tokens}"
        )
    if not num_centroids < sample_size <= num_tokens:
        raise ValueError(
            "sample_size must satisfy num_centroids < sample_size <= num_tokens, "
            f"got sample={sample_size}, centroids={num_centroids}, tokens={num_tokens}"
        )
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(num_tokens, size=sample_size, replace=False)
    sample = np.asarray(vectors[sample_indices], dtype=np.float32)
    permutation = rng.permutation(sample_size)
    return _train_codec_from_sample(
        sample,
        permutation=permutation,
        num_centroids=num_centroids,
        seed=seed,
        kmeans_niters=kmeans_niters,
        use_gpu=use_gpu,
    )


def _train_codec_from_sample(
    sample: np.ndarray,
    *,
    permutation: np.ndarray,
    num_centroids: int,
    seed: int,
    kmeans_niters: int,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train on the same ordered global-token sample in either build path."""
    faiss = _import_faiss()
    if use_gpu and not hasattr(faiss, "StandardGpuResources"):
        raise RuntimeError(
            "GPU residual compression requires a GPU-enabled FAISS build"
        )
    sample = np.asarray(sample, dtype=np.float32)
    sample_size, embedding_dim = sample.shape
    if not 1 < num_centroids <= sample_size:
        raise ValueError("num_centroids must be in (1, sample_size]")
    if permutation.shape != (sample_size,):
        raise ValueError("sample permutation has the wrong size")
    heldout_size = min(max(1, int(0.05 * sample_size)), 50_000)
    if sample_size - heldout_size < num_centroids:
        raise ValueError(
            "training sample after the held-out split must contain at least one "
            "row per centroid"
        )
    heldout = np.ascontiguousarray(sample[permutation[:heldout_size]])
    training = np.ascontiguousarray(sample[permutation[heldout_size:]])
    kmeans = faiss.Kmeans(
        embedding_dim,
        num_centroids,
        niter=kmeans_niters,
        gpu=use_gpu,
        seed=seed,
    )
    kmeans.train(training)
    centroids = _normalize_rows(kmeans.centroids).astype(np.float16)
    assignment_index, assignment_resources = _make_faiss_index(
        faiss, centroids.astype(np.float32), use_gpu=use_gpu
    )
    _, heldout_codes = assignment_index.search(heldout, 1)
    del assignment_index
    del assignment_resources
    heldout_residuals = heldout - centroids[heldout_codes[:, 0]].astype(np.float32)
    residual_tensor = torch.from_numpy(heldout_residuals)
    cutoffs = torch.quantile(
        residual_tensor,
        torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32),
    ).numpy()
    weights = torch.quantile(
        residual_tensor,
        torch.tensor([0.125, 0.375, 0.625, 0.875], dtype=torch.float32),
    ).numpy()
    return centroids, cutoffs.astype(np.float32), weights.astype(np.float32)


def _copy_sidecar(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"missing ColBERT artifact sidecar: {source}")
    shutil.copy2(source, destination)


def compress_colbert_window_artifact(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    num_centroids: int | None = None,
    sample_size: int | None = None,
    seed: int = 123,
    kmeans_niters: int = 4,
    batch_tokens: int = 4096,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Create a rollback-safe 2-bit derivative of a finalized FP16 artifact."""

    source_path = Path(source_dir).resolve()
    output_path = Path(output_dir).resolve()
    if source_path == output_path:
        raise ValueError("output_dir must differ from source_dir")
    if output_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing residual artifact: {output_path}"
        )
    if batch_tokens <= 0:
        raise ValueError(f"batch_tokens must be positive, got {batch_tokens}")
    if kmeans_niters <= 0:
        raise ValueError(f"kmeans_niters must be positive, got {kmeans_niters}")
    source_index_path = source_path / "index.json"
    source_data_path = source_path / "data"
    source_data_index_path = source_data_path / "index.json"
    source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    source_data_index = json.loads(source_data_index_path.read_text(encoding="utf-8"))
    representation_store.validate_sentence_encoding(source_index)
    if source_data_index.get("subchunk_id_layout") != "vector_row":
        raise ValueError("source artifact requires integer-ID conversion")
    db_reference = source_index.get("db_manifest")
    if not isinstance(db_reference, dict):
        raise ValueError("source artifact requires a DB manifest reference")
    representation_store.read_referenced_db_manifest(
        artifact_dir=source_path,
        reference=db_reference,
    )
    representation_store.load_subchunk_offsets(
        source_data_path / source_data_index["offsets_file"],
        int(source_data_index["num_cacheables"]),
        int(source_data_index["num_tokens"]),
    )
    vectors_file = source_data_index.get("vectors_file")
    if not isinstance(vectors_file, str) or not vectors_file:
        raise ValueError("source FP16 artifact requires vectors_file")
    num_tokens = int(source_data_index["num_tokens"])
    embedding_dim = int(source_data_index["embedding_dim"])
    if embedding_dim <= 0 or embedding_dim % 4 != 0:
        raise ValueError(
            "2-bit residual storage requires embedding_dim divisible by four, "
            f"got {embedding_dim}"
        )
    source_vectors_path = source_data_path / vectors_file
    expected_vector_bytes = num_tokens * embedding_dim * np.dtype(np.float16).itemsize
    source_stat = source_vectors_path.stat()
    if source_stat.st_size != expected_vector_bytes:
        raise ValueError(
            "source vector file size does not match its data index: "
            f"actual={source_stat.st_size}, expected={expected_vector_bytes}"
        )
    vectors = np.memmap(
        source_vectors_path,
        dtype=np.float16,
        mode="r",
        shape=(num_tokens, embedding_dim),
    )
    resolved_centroids = (
        _default_num_centroids(num_tokens) if num_centroids is None else num_centroids
    )
    resolved_sample_size = (
        min(num_tokens, 100 * resolved_centroids)
        if sample_size is None
        else sample_size
    )
    with tqdm(
        total=num_tokens, desc="Compress representation payload", unit="token"
    ) as progress:
        progress.set_postfix_str("training codebook")
        centroids, bucket_cutoffs, bucket_weights = _train_codec(
            vectors,
            num_centroids=resolved_centroids,
            sample_size=resolved_sample_size,
            seed=seed,
            kmeans_niters=kmeans_niters,
            use_gpu=use_gpu,
        )
        faiss = _import_faiss()
        assignment_index, assignment_resources = _make_faiss_index(
            faiss, centroids.astype(np.float32), use_gpu=use_gpu
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        staging_path = Path(
            tempfile.mkdtemp(
                prefix=f".{output_path.name}.building-", dir=output_path.parent
            )
        )
        try:
            staging_data = staging_path / "data"
            staging_data.mkdir()
            (staging_path / "comp").mkdir()
            files = {
                key: staging_path / path
                for key, path in representation_store.STORE_FILES.items()
            }
            _copy_sidecar(
                source_data_path / source_data_index["offsets_file"],
                files["offsets_file"],
            )

            centroids.tofile(files["centroids_file"])
            np.save(files["bucket_cutoffs_file"], bucket_cutoffs)
            np.save(files["bucket_weights_file"], bucket_weights)
            record_dtype = representation_store.colbert_2bit_token_record_dtype(
                embedding_dim
            )
            progress.set_postfix_str("writing 2-bit records")
            with files["token_records_file"].open("wb") as token_records_handle:
                for start in range(0, num_tokens, batch_tokens):
                    end = min(start + batch_tokens, num_tokens)
                    source_bytes = vectors[start:end].tobytes(order="C")
                    batch = np.frombuffer(source_bytes, dtype=np.float16).reshape(
                        end - start, embedding_dim
                    )
                    records = encode_2bit_records(
                        batch,
                        assignment_index,
                        centroids,
                        bucket_cutoffs,
                        bucket_weights,
                    )
                    token_records_handle.write(records.tobytes(order="C"))
                    progress.update(end - start)

            progress.set_postfix_str("finalizing store")
            final_source_stat = source_vectors_path.stat()
            if (
                final_source_stat.st_size != source_stat.st_size
                or final_source_stat.st_mtime_ns != source_stat.st_mtime_ns
            ):
                raise RuntimeError("source FP16 vector file changed during conversion")

            source_db_manifest = (source_path / db_reference["path"]).resolve()
            config, info = representation_store.store_metadata(
                {
                    **source_index,
                    "db_manifest": {
                        "path": os.path.relpath(source_db_manifest, start=output_path)
                    },
                },
                {
                    **source_data_index,
                    "num_centroids": resolved_centroids,
                },
            )
            for name, data in (("config.json", config), ("info.json", info)):
                (staging_path / name).write_text(
                    json.dumps(data, indent=2) + "\n", encoding="utf-8"
                )
            if output_path.exists():
                raise FileExistsError(
                    f"refusing to overwrite existing residual artifact: {output_path}"
                )
            os.replace(staging_path, output_path)
        except BaseException:
            shutil.rmtree(staging_path, ignore_errors=True)
            raise
        finally:
            del assignment_index
            del assignment_resources

    return {
        "source_dir": str(source_path),
        "output_dir": str(output_path),
        "num_tokens": num_tokens,
        "embedding_dim": embedding_dim,
        "num_centroids": resolved_centroids,
        "sample_size": resolved_sample_size,
        "nbits": RESIDUAL_NBITS,
        "source_vector_bytes": expected_vector_bytes,
        "compressed_vector_bytes": num_tokens * record_dtype.itemsize,
        "token_norm_bytes": num_tokens * np.dtype(np.float32).itemsize,
    }
