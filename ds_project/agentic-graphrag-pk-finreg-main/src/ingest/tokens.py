"""Token counting with the embedder's tokenizer (bge-small-en-v1.5, 512-token limit).

Falls back to tiktoken cl100k (and then a word heuristic) when the HF tokenizer can't be
loaded, and says so via ``TOKENIZER_NAME``.
"""

from __future__ import annotations

from functools import lru_cache

EMBEDDER = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _backend():
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_pretrained(EMBEDDER)
        tok.no_truncation()
        return EMBEDDER, lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    except Exception:  # noqa: BLE001, S110 - offline or package missing: fall back below
        pass
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return "tiktoken:cl100k_base", lambda s: len(enc.encode(s, disallowed_special=()))
    except Exception:  # noqa: BLE001 - last-resort heuristic
        return "words*1.3", lambda s: int(len(s.split()) * 1.3) + 1


def count_tokens(text: str) -> int:
    return _backend()[1](text)


def tokenizer_name() -> str:
    return _backend()[0]
