"""Construct the compressor for an evaluation run."""

import os
from pathlib import Path

from compressor.methods import ColBERTSlidingRegionCompressor
from materialize.colbert.representation_store import ColBERTWindowArtifact


def initialize_compressor(*, artifact_dir: Path, db_dir: str, model_name: str):

    print(f"ColBERT window compression enabled. Loading artifact: {artifact_dir}")
    artifact = ColBERTWindowArtifact(artifact_dir)
    artifact.validate_db_manifest(db_dir)
    tokenizer_name = artifact.db_manifest.get("tokenizer_name")
    if tokenizer_name != model_name:
        raise ValueError(
            "DB tokenizer_name does not match MODEL_NAME: "
            f"db={tokenizer_name!r}, runtime={model_name!r}, db_dir={db_dir!r}"
        )
    encoder_name = os.getenv("CASS_MODEL_NAME", "lightonai/LateOn")
    if artifact.config["model_name"] != encoder_name:
        raise ValueError(
            "CASS_MODEL_NAME does not match the ColBERT window artifact: "
            f"runtime={encoder_name!r}, artifact={artifact.config['model_name']!r}"
        )

    query_maxlen = os.getenv("CASS_QUERY_MAXLEN")
    compressor = ColBERTSlidingRegionCompressor(
        artifact=artifact,
        query_maxlen=int(query_maxlen) if query_maxlen is not None else None,
        query_truncation_side=os.getenv("CASS_QUERY_TRUNCATION_SIDE", "right")
        .strip()
        .lower(),
    )
    warmup_time = compressor.warmup_query_encoder()
    print(f"Query encoder warmup completed in {warmup_time:.4f} seconds")
    return compressor
