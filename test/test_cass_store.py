from unittest.mock import Mock

import numpy as np
import pytest
import torch

from chunk import CacheableChunk
from materialize.colbert.compress import encode_2bit_records
from materialize.colbert.representation_store import (
    STORE_FILES,
    ColBERTWindowData,
    load_subchunk_offsets,
)
from subchunk_catalog import (
    SubchunkWriter,
    cacheables_from_metadata,
    load_subchunks,
    pack_regions,
    pack_subchunk_range,
    unpack_regions,
)


def test_catalog_assigns_row_ids_across_documents(tmp_path):
    first = CacheableChunk("a::sent_0", "Café.", prompt_token_count=2)
    second = CacheableChunk("b::sent_0", "Next.", prompt_token_count=3)
    writer = SubchunkWriter(tmp_path)
    try:
        writer.add_document([first])
        writer.add_document([second])
        assert not (tmp_path / "subchunks.jsonl").exists()
        writer.finish()
    finally:
        writer.close()

    assert (first.id, second.id) == (0, 1)
    assert first.sentence_ids == [0]
    assert load_subchunks(str(tmp_path)) == [["Café.", 2], ["Next.", 3]]


def test_region_ranges_round_trip_in_retrieval_chunk_order():
    metadata = {
        **pack_subchunk_range([4, 5, 6]),
        **pack_regions([(0, [0, 1]), (1, [1, 2])]),
        "parent_doc_id": "doc",
    }

    assert unpack_regions(metadata, [4, 5, 6]) == [(0, (0, 1)), (1, (1, 2))]
    with pytest.raises(ValueError, match="runtime subchunk order"):
        unpack_regions(metadata, [5, 4, 6])

    changes = {**metadata, "region_ends": [2, 4]}
    with pytest.raises(ValueError, match="invalid region bounds"):
        unpack_regions(changes, [4, 5, 6])


@pytest.mark.parametrize("bounds", [(-1, 1), (0, 0), (1, 3)])
def test_catalog_rejects_out_of_bounds_rows(bounds):
    start, end = bounds
    metadata = {"subchunk_start": start, "subchunk_end": end, "parent_doc_id": "doc"}

    with pytest.raises(ValueError, match="invalid subchunk range"):
        cacheables_from_metadata(metadata, [["first", 1], ["second", 2]])


def test_offset_file_must_end_at_the_recorded_token_count(tmp_path):
    offsets = tmp_path / "offsets.npy"
    np.save(offsets, np.array([0, 1, 3], dtype=np.int64))

    with pytest.raises(ValueError, match="offsets do not match"):
        load_subchunk_offsets(offsets, num_subchunks=2, num_tokens=4)


@pytest.mark.parametrize("batch_decode", [False, True])
def test_2bit_store_reconstructs_vectors_by_row_in_requested_order(
    tmp_path, batch_decode
):
    paths = {key: tmp_path / value for key, value in STORE_FILES.items()}
    for path in paths.values():
        path.parent.mkdir(exist_ok=True)

    centroids = np.array([[0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float16)
    weights = np.array([-0.5, -0.125, 0.25, 0.75], dtype=np.float32)
    cutoffs = np.array([-0.25, 0, 0.5], dtype=np.float32)
    vectors = np.array(
        [
            [-0.5, -0.125, 0.25, 0.75],
            [1.75, 0.25, -0.125, -0.5],
            [0.75, 0.25, -0.125, -0.5],
        ],
        dtype=np.float32,
    )
    assignment = Mock()
    assignment.search.return_value = (np.zeros((3, 1)), np.array([[0], [1], [0]]))
    records = encode_2bit_records(vectors, assignment, centroids, cutoffs, weights)
    records.tofile(paths["token_records_file"])
    centroids.tofile(paths["centroids_file"])
    np.save(paths["offsets_file"], np.array([0, 1, 3], dtype=np.int64))
    np.save(paths["bucket_weights_file"], weights)
    np.save(paths["bucket_cutoffs_file"], cutoffs)

    data = ColBERTWindowData(
        tmp_path / "data",
        {"embedding_dim": 4, "num_centroids": 2},
        {"num_subchunks": 2, "num_tokens": 3},
    )
    second, missing, first, repeated = data.vectors_for_cacheable_ids(
        [1, None, 0, 0], batch_decode=batch_decode
    )

    expected = torch.nn.functional.normalize(torch.from_numpy(vectors), dim=1)
    torch.testing.assert_close(second, expected[1:])
    assert missing.shape == (0, 4)
    torch.testing.assert_close(first, expected[:1])
    torch.testing.assert_close(repeated, expected[:1])
