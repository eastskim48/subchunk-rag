"""Canonical prompt construction for inference."""

from typing import List

DEFAULT_SYSTEM_PROMPT = (
    "Answer the question using only the provided context.\n"
    "You may combine facts from different parts of the context, but do not use "
    "outside knowledge or guess missing facts.\n"
    "If the context does not provide enough information to answer the question, "
    'output exactly "Insufficient information".\n'
    "Otherwise, output only a short, direct answer.\n"
    "Do not include explanations or repeat the question."
)


def clean_answer(text):
    # FIXME: temporal solution
    text = text.replace("Answer: ", "").strip()
    for marker in ("Question: ", "Passage: ", "\n", "\r"):
        if marker in text:
            text = text.split(marker)[0].strip()
    return text


class PromptProcessor:
    """Build prompt-visible passage and query text in the selected format."""

    SUPPORTED_FORMATS = {"raw_chunk_first", "chat_system_user"}

    def __init__(
        self,
        tokenizer,
        system_prompt: str,
        prompt_format: str = "raw_chunk_first",
    ):
        if prompt_format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported prompt_format={prompt_format!r}; "
                f"expected one of {sorted(self.SUPPORTED_FORMATS)}"
            )
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.prompt_format = prompt_format

    def format_passage_chunk(self, passage: str) -> str:
        return f"{passage.strip()}\n\n"

    def format_passages(self, passages: List[str]) -> str:
        return "".join(
            self.format_passage_chunk(passage)
            for passage in passages
            if passage and passage.strip()
        )

    def build_query_prompt(self, query: str) -> str:
        return self.build_qa_prompt(query, passages=[])

    def build_qa_prompt(self, query: str, passages: List[str]) -> str:
        if self.prompt_format == "chat_system_user":
            return self._build_chat_prompt(query=query, passages=passages)
        context = self.format_passages(passages) if passages else ""
        return f"{context}{self.system_prompt}\n\nQuestion: {query.strip()}\nAnswer:"

    def build_chat_messages(
        self, query: str, passages: List[str]
    ) -> list[dict[str, str]]:
        user_content = (
            f"Context:\n{self.format_passages(passages)}Question:\n{query.strip()}"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _build_chat_prompt(self, query: str, passages: List[str]) -> str:
        return self.render_chat_messages(self.build_chat_messages(query, passages))

    def render_chat_messages(self, messages: list[dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if self.tokenizer.bos_token and prompt.startswith(self.tokenizer.bos_token):
            prompt = prompt[len(self.tokenizer.bos_token) :]
        return prompt

    def tokenize_full_prompts(self, prompts: List[str], *, device: str | None = "cuda"):
        original_padding_side = self.tokenizer.padding_side
        original_truncation_side = self.tokenizer.truncation_side
        try:
            self.tokenizer.padding_side = "left"
            self.tokenizer.truncation_side = "left"
            tokens = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                padding_side="left",
            )
            return tokens if device is None else tokens.to(device)
        finally:
            self.tokenizer.padding_side = original_padding_side
            self.tokenizer.truncation_side = original_truncation_side
