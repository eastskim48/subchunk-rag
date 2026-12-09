from unittest.mock import Mock

import pytest

from cass import CASS
from chunk import CacheableChunk, RetrievableChunk
from vectordb import ChromaDB


def test_chroma_batch_restores_rows_without_changing_result_order(
    tmp_path, monkeypatch
):
    (tmp_path / "subchunks.jsonl").write_text(
        '["First subchunk.",2]\n["Second subchunk.",3]\n["Third subchunk.",4]\n',
        encoding="utf-8",
    )
    collection = Mock()
    collection.query.return_value = {
        "ids": [["doc-1", "doc-0"], ["doc-2"]],
        "documents": [
            ["Exact first retrieved text.", "Exact second retrieved text."],
            ["Third."],
        ],
        "metadatas": [
            [
                {"parent_doc_id": "parent", "subchunk_start": 1, "subchunk_end": 3},
                {"parent_doc_id": "parent", "subchunk_start": 0, "subchunk_end": 1},
            ],
            [{"parent_doc_id": "other", "subchunk_start": 2, "subchunk_end": 3}],
        ],
    }
    monkeypatch.setattr(ChromaDB, "_get_chroma_client", Mock(return_value=collection))

    results = ChromaDB(str(tmp_path)).find_top_k_docs(
        2, ["first question", "second question"]
    )

    assert [[chunk.id for chunk in batch] for batch in results] == [
        ["doc-1", "doc-0"],
        ["doc-2"],
    ]
    assert results[0][0].text == "Exact first retrieved text."
    assert [unit.id for unit in results[0][0].cacheables] == [1, 2]
    assert [unit.prompt_token_count for unit in results[0][0].cacheables] == [3, 4]
    collection.query.assert_called_once_with(
        query_texts=["first question", "second question"],
        n_results=2,
        include=["metadatas", "documents"],
    )


def test_uncompressed_search_preserves_the_whole_chunk_as_one_passage():
    original = RetrievableChunk(
        id="doc",
        text="Exact text cut at a retrieval-token boundary.",
        cacheables=[CacheableChunk(0, "A sentence extending beyond the boundary.")],
    )
    retriever = Mock()
    retriever.find_top_k_docs.return_value = [[original]]
    cass = CASS(artifact_dir=None, retriever=retriever)

    [[chunk]] = cass.search_batch(["question"], top_k=3, token_budget=None)

    assert [unit.text for unit in chunk.cacheables] == [original.text]
    assert original.cacheables[0].text == "A sentence extending beyond the boundary."
    retriever.find_top_k_docs.assert_called_once_with(queries=["question"], top_k=3)


def test_empty_retrieval_batch_does_not_query_the_database():
    retriever = Mock()
    cass = CASS(artifact_dir=None, retriever=retriever)

    assert cass.retrieve_batch([]) == []
    retriever.find_top_k_docs.assert_not_called()


@pytest.mark.parametrize(
    ("queries", "top_k"), [(["question"], 0), ([" "], 1), ("question", 1)]
)
def test_invalid_retrieval_input_is_rejected_before_querying(queries, top_k):
    retriever = Mock()
    cass = CASS(artifact_dir=None, retriever=retriever)

    with pytest.raises(ValueError):
        cass.retrieve_batch(queries, top_k=top_k)

    retriever.find_top_k_docs.assert_not_called()
