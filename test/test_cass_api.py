from unittest.mock import Mock

import pytest

from cass import CASS
from chunk import CacheableChunk, RetrievableChunk


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("raw", "First.\n\nSecond.\n\nUse context.\n\nQuestion: Why?\nAnswer:"),
        (
            "chat",
            [
                {"role": "system", "content": "Use context."},
                {
                    "role": "user",
                    "content": "Context:\nFirst.\n\nSecond.\n\nQuestion:\nWhy?",
                },
            ],
        ),
    ],
)
def test_retrieve_context_formats_pre_retrieved_text_without_searching(
    template, expected
):
    retriever = Mock()
    cass = CASS(artifact_dir=None, retriever=retriever)

    result = cass.retrieve_context(
        " Why? ",
        retrieved=[RetrievableChunk("a", "First."), RetrievableChunk("b", "Second.")],
        template=template,
        system_prompt="Use context.",
    )

    assert result.chunks == ["First.", "Second."]
    assert result.context == "First.\n\nSecond."
    assert result.query == " Why? "
    assert result.message == expected
    retriever.find_top_k_docs.assert_not_called()


def test_retrieve_context_compresses_supplied_chunks_once():
    retrieved = [RetrievableChunk("doc", "Stored search text.")]
    selected = RetrievableChunk(
        "doc", "", cacheables=[CacheableChunk(0, "Selected text.")]
    )
    retriever = Mock()
    compressor = Mock()
    compressor.compress_batch_top_k_docs.return_value = [[selected]]
    cass = CASS(artifact_dir=None, retriever=retriever, compressor=compressor)

    result = cass.retrieve_context("Question?", retrieved=retrieved, token_budget=12)

    assert result.chunks == ["Selected text."]
    retriever.find_top_k_docs.assert_not_called()
    compressor.clear_inter_batch_cache.assert_called_once_with()
    compressor.compress_batch_top_k_docs.assert_called_once_with(
        batch_top_k_docs=[retrieved], batch_queries=["Question?"], token_budget=12
    )


def test_unknown_context_template_is_rejected_before_retrieval():
    retriever = Mock()
    cass = CASS(artifact_dir=None, retriever=retriever)

    with pytest.raises(ValueError, match="template must be"):
        cass.retrieve_context("Question?", template="other")

    retriever.find_top_k_docs.assert_not_called()
