from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from chunk import CacheableChunk, RetrievableChunk
from compressor.methods.region import ColBERTSlidingRegionCompressor
from compressor.methods.scoring import aggregate_sentence_maxsim, sentence_token_maxsim


def test_maxsim_takes_one_maximum_per_query_token_across_the_region():
    query = torch.eye(2)
    sentence_vectors = [
        torch.tensor([[2.0, -1.0], [0.0, 1.0]]),
        torch.empty((0, 2)),
        torch.tensor([[-1.0, 3.0]]),
    ]

    scores = sentence_token_maxsim(query, sentence_vectors)

    torch.testing.assert_close(
        scores,
        torch.tensor([[2.0, 1.0], [-torch.inf, -torch.inf], [-1.0, 3.0]]),
    )
    assert aggregate_sentence_maxsim(scores, [[0, 2], [2], []]) == [
        5.0,
        2.0,
        -float("inf"),
    ]


@pytest.fixture
def ranked_candidates():
    units = [
        CacheableChunk(row, text, parent_doc_id="doc", prompt_token_count=count)
        for row, (text, count) in enumerate(
            [("Alpha", 2), ("Beta", 2), ("Gamma", 2), ("Lower score", 1)]
        )
    ]
    low = RetrievableChunk(
        "low", "Lower score", [units[3]], metadata={"parent_doc_id": "doc"}
    )
    high = RetrievableChunk(
        "high", "Alpha Beta Gamma", units[:3], metadata={"parent_doc_id": "doc"}
    )
    specs = {"low": [(0, (0,))], "high": [(0, (0, 1)), (1, (1, 2))]}
    vectors = {
        "low": [torch.tensor([[0.5, 0.5]])],
        "high": [
            torch.tensor([[1.0, 0.0]]),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([[0.25, 0.25]]),
        ],
    }

    compressor = ColBERTSlidingRegionCompressor.__new__(ColBERTSlidingRegionCompressor)
    compressor.encoder = SimpleNamespace(encode_queries=lambda queries: [torch.eye(2)])
    compressor.artifact = SimpleNamespace(
        prefetch_docs=Mock(),
        region_specs_for_doc=lambda doc, budget: specs[doc.id],
        vectors_for_doc=lambda doc: vectors[doc.id],
    )
    compressor.region_token_budget = 10
    compressor.token_budget = 100
    compressor._token_len_cache = {}
    compressor._sliding_region_spec_cache = {}
    return compressor, [low, high]


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        (3, [[], []]),
        (4, [[], [[0, 1]]]),
        (5, [[], [[0, 1]]]),
        (6, [[], [[0, 1], [2]]]),
        (7, [[[3]], [[0, 1], [2]]]),
    ],
)
def test_compression_ranks_regions_deduplicates_and_stops_at_overflow(
    ranked_candidates, budget, expected
):
    compressor, docs = ranked_candidates

    [compressed] = compressor.compress_batch_top_k_docs(
        [docs], ["query"], token_budget=budget
    )

    assert [
        [unit.sentence_ids for unit in doc.cacheables] for doc in compressed
    ] == expected
    assert [[unit.id for unit in doc.cacheables] for doc in docs] == [[3], [0, 1, 2]]
