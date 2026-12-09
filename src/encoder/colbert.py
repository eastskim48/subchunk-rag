"""Encode queries and documents with LateOn."""

from __future__ import annotations

import torch
from tqdm import tqdm

from encoder.lateon import LATEON_MODEL, LateOnCheckpoint


class ColBERTEncoder:
    """Share ColBERT tensorization and encoding across offline and online paths."""

    def __init__(
        self,
        model_name: str,
        device: str,
        batch_size: int,
        doc_maxlen: int | None = None,
        query_maxlen: int | None = None,
        query_truncation_side: str = "right",
    ):
        if model_name != LATEON_MODEL:
            raise ValueError(
                f"unsupported ColBERT encoder model: {model_name!r}; expected {LATEON_MODEL!r}"
            )
        self.checkpoint = LateOnCheckpoint(
            device=device,
            doc_maxlen=doc_maxlen,
            query_maxlen=query_maxlen,
        )
        self.encoder_impl = "lateon_transformers"
        actual_device = next(self.checkpoint.parameters()).device
        requested_device = torch.device(device)
        if actual_device.type != requested_device.type:
            raise RuntimeError(
                "ColBERT checkpoint loaded on the wrong device: "
                f"requested={requested_device}, actual={actual_device}"
            )
        if query_truncation_side not in {"left", "right"}:
            raise ValueError(
                "query_truncation_side must be 'left' or 'right', got "
                f"{query_truncation_side!r}"
            )
        self.checkpoint.query_tokenizer.tok.truncation_side = query_truncation_side
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.doc_maxlen = int(self.checkpoint.doc_tokenizer.doc_maxlen)
        self.query_maxlen = int(self.checkpoint.query_tokenizer.query_maxlen)
        max_position_embeddings = int(
            self.checkpoint.bert.config.max_position_embeddings
        )
        if self.query_maxlen > max_position_embeddings:
            raise ValueError(
                "query_maxlen exceeds the ColBERT backbone position limit: "
                f"query_maxlen={self.query_maxlen}, "
                f"max_position_embeddings={max_position_embeddings}"
            )
        self.dim = int(self.checkpoint.colbert_config.dim)
        self.doc_tokenizer = self.checkpoint.doc_tokenizer.tok
        self.doc_token_overhead = (
            len(
                self.doc_tokenizer(
                    [""],
                    padding=False,
                    truncation=False,
                    add_special_tokens=True,
                    verbose=False,
                )["input_ids"][0]
            )
            + 1
        )

    def token_counts_without_specials(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        encoded = self.doc_tokenizer(
            [text.strip() for text in texts],
            padding=False,
            truncation=False,
            add_special_tokens=False,
            verbose=False,
        )
        return [len(input_ids) for input_ids in encoded["input_ids"]]

    def tensorize_docs_with_offsets(
        self, texts: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self.checkpoint.doc_tokenizer.tokenize(texts, offsets=True)
        return (
            encoded["input_ids"],
            encoded["attention_mask"],
            encoded["offset_mapping"],
        )

    @staticmethod
    def _center_positions(
        offsets: torch.Tensor,
        doc_mask: torch.Tensor,
        center_start: int,
        center_end: int,
    ) -> list[int]:
        selected: list[int] = []
        fallback: list[int] = []
        for token_idx, ((begin, end), valid) in enumerate(
            zip(offsets.tolist(), doc_mask.tolist())
        ):
            if not valid or (begin == 0 and end == 0):
                continue
            fallback.append(token_idx)
            if end > center_start and begin < center_end:
                selected.append(token_idx)
        return selected or fallback

    def encode_document_spans(
        self,
        texts: list[str],
        center_spans: list[tuple[int, int]],
        show_progress: bool = False,
    ) -> list[torch.Tensor]:
        if len(texts) != len(center_spans):
            raise ValueError(
                "texts and center_spans must have the same length: "
                f"texts={len(texts)}, center_spans={len(center_spans)}"
            )

        vectors: list[torch.Tensor] = []
        iterator = range(0, len(texts), self.batch_size)
        for start in tqdm(
            iterator,
            desc="encode official colbert documents",
            disable=not show_progress,
            leave=False,
        ):
            batch_texts = texts[start : start + self.batch_size]
            batch_spans = center_spans[start : start + self.batch_size]
            ids, mask, offsets = self.tensorize_docs_with_offsets(batch_texts)
            with torch.no_grad():
                doc_vectors, doc_mask = self.checkpoint.doc(
                    ids,
                    mask,
                    keep_dims="return_mask",
                    to_cpu=True,
                )
            doc_mask = doc_mask.squeeze(-1).detach().cpu()
            offsets = offsets.detach().cpu()
            for row_idx, (center_start, center_end) in enumerate(batch_spans):
                positions = self._center_positions(
                    offsets[row_idx],
                    doc_mask[row_idx],
                    int(center_start),
                    int(center_end),
                )
                if positions:
                    vectors.append(
                        doc_vectors[row_idx, positions].contiguous().to(torch.float16)
                    )
                else:
                    vectors.append(torch.empty((0, self.dim), dtype=torch.float16))
        return vectors

    def encode_queries(self, queries: list[str]) -> list[torch.Tensor]:
        with torch.inference_mode():
            query_vectors = self.checkpoint.queryFromText(
                queries,
                bsize=self.batch_size,
                to_cpu=True,
            )
        return [row.to(torch.float32).contiguous() for row in query_vectors]
