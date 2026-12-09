import re

import pytest

from materialize.splitter import SentenceWiseSplitter
from materialize.splitter.parser import SentenceParser


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(f"token-{token_id}" for token_id in token_ids)

    def __call__(self, text, return_offsets_mapping=False, **kwargs):
        if isinstance(text, list):
            rows = [self(item, return_offsets_mapping) for item in text]
            return {key: [row[key] for row in rows] for key in rows[0]}
        offsets = [match.span() for match in re.finditer(r"\S+", text)]
        result = {"input_ids": list(range(len(offsets)))}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


@pytest.fixture
def splitter_factory():
    tokenizer = WordTokenizer()

    def make_splitter(size, limit=None):
        return SentenceWiseSplitter(
            tokenizer=tokenizer,
            cacheable_chunk_size=None,
            retrievable_chunk_size=size,
            max_subchunk_tokens=limit,
            parser=SentenceParser(tokenizer, long_unit_tokenizer=tokenizer),
        )

    return make_splitter


@pytest.mark.parametrize(
    ("size", "members"),
    [(2, [[0], [1], [2]]), (3, [[0, 1], [1, 2]])],
)
def test_retrieval_windows_use_half_open_source_spans(splitter_factory, size, members):
    result = splitter_factory(size).split_text(
        "doc", "Alpha Beta. Gamma Delta. Epsilon Zeta."
    )

    assert [(unit.chunk_start, unit.chunk_end) for unit in result.chunks] == [
        (0, 2),
        (2, 4),
        (4, 6),
    ]
    assert [
        [unit.id for unit in chunk.cacheables] for chunk in result.retrievable_chunks
    ] == [[f"doc::sent_{row}" for row in group] for group in members]
    assert [
        (chunk.metadata["source_token_start"], chunk.metadata["source_token_end"])
        for chunk in result.retrievable_chunks
    ] == [(start, min(start + size, 6)) for start in range(0, 6, size)]


def test_long_sentence_preserves_unicode_and_source_positions(splitter_factory):
    text = "Café crème brûlée déjà vu."
    result = splitter_factory(size=4, limit=2).split_text("doc", text)

    assert [unit.text for unit in result.chunks] == ["Café crème", "brûlée déjà", "vu."]
    assert " ".join(unit.text for unit in result.chunks) == text
    assert [(unit.chunk_start, unit.chunk_end) for unit in result.chunks] == [
        (0, 2),
        (2, 4),
        (4, 5),
    ]
    assert [unit.prompt_token_count for unit in result.chunks] == [2, 2, 1]


def test_blank_document_produces_no_chunks(splitter_factory):
    result = splitter_factory(size=3).split_text("doc", " \n ")

    assert result.chunks == []
    assert result.retrievable_chunks == []
