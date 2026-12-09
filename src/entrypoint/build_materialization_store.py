"""Build a subchunk catalog and representation store for an existing search index."""

import os
import sys
from pathlib import Path
from tempfile import mkdtemp

import fire

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from materialize.colbert.materializer import build_colbert_subchunks  # noqa: E402
from materialize.vectordb.catalog_rebuild import (  # noqa: E402
    rebuild_subchunk_catalog,
    verify_retrieval_index,
)

COLBERT_MODEL_NAME = "lightonai/LateOn"


def main(
    datastore_dir: str,
    docs_dir: str | None = None,
    model_name: str | None = None,
    batch_size: int | None = None,
    db_batch_size: int = 2048,
    context_budget: int = 180,
    validation_batch_size: int = 2048,
    num_centroids: int | None = None,
    sample_size: int | None = None,
    seed: int = 123,
    kmeans_niters: int = 4,
    batch_tokens: int = 4096,
    *,
    source_db: str | None = None,
    compression: str = "2bit",
    max_unit_tokens: int = 100,
    workers: int = 32,
    source_manifest: str | None = None,
    legacy_chunks: str | None = None,
):
    """Build cass/ from a prepared db/, or rebuild both from source_db."""
    if compression not in {"2bit", "none"}:
        raise ValueError("compression must be '2bit' or 'none'")

    output = Path(datastore_dir).resolve()
    db_dir = output / "db"
    artifact_dir = output / "cass"
    staged = None
    if source_db is not None:
        if not docs_dir:
            raise ValueError("docs_dir is required to rebuild a catalog from source_db")
        source_path = Path(source_db).resolve()
        if output.is_relative_to(source_path):
            raise ValueError("datastore_dir must be outside source_db")
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
        rebuilt_db = staged / "db"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        rebuild_subchunk_catalog(
            source_db=source_path,
            docs_dir=Path(docs_dir),
            output_db=rebuilt_db,
            log_dir=staged / "catalog_build",
            max_unit_tokens=max_unit_tokens,
            region_tokens=context_budget,
            workers=workers,
            source_manifest=Path(source_manifest) if source_manifest else None,
            legacy_chunks=Path(legacy_chunks) if legacy_chunks else None,
        )
        db_dir = rebuilt_db
        artifact_dir = staged / "cass"

    resolved_model_name = model_name or COLBERT_MODEL_NAME
    resolved_batch_size = 32 if batch_size is None else batch_size

    summary = build_colbert_subchunks(
        output_dir=str(artifact_dir),
        db_dir=str(db_dir),
        docs_dir=docs_dir,
        model_name=resolved_model_name,
        device="cuda",
        use_gpu=True,
        batch_size=resolved_batch_size,
        db_batch_size=db_batch_size,
        context_budget=context_budget,
        validation_batch_size=validation_batch_size,
        num_centroids=num_centroids,
        sample_size=sample_size,
        seed=seed,
        kmeans_niters=kmeans_niters,
        batch_tokens=batch_tokens,
        compression=compression,
    )
    if staged is None:
        print(f"Materialization store built: {summary}")
    else:
        verify_retrieval_index(source_path, rebuilt_db, staged / "catalog_build")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
        print(f"Materialization store built: {output}")


if __name__ == "__main__":
    fire.Fire(main)
