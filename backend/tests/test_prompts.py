"""Phase 10 — tokenizer + prompt builder tests.

A deterministic fake encoder counts tokens as whitespace-separated words, so the
suite runs without tiktoken. The prompt tests verify exact (deterministic)
output, budget packing that cuts lowest-ranked chunks first, and source
metadata flowing into the context blocks.
"""

from __future__ import annotations

import pytest
import structlog

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, ValidationError
from app.core.prompts import SYSTEM_INSTRUCTIONS, PromptBuilder, format_source
from app.core.tokenizer import Tokenizer
from app.vectorstore import VectorSearchResult


class _FakeEncoder:
    """Whitespace tokenizer: one token per word; decode rejoins them."""

    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _tokenizer() -> Tokenizer:
    return Tokenizer(
        Settings(),
        structlog.get_logger("test_prompts"),
        encoder_factory=lambda: _FakeEncoder(),
    )


def _builder(**overrides: object) -> PromptBuilder:
    settings = Settings(**overrides)
    log = structlog.get_logger("test_prompts")
    return PromptBuilder(settings, log, tokenizer=Tokenizer(settings, log, encoder_factory=lambda: _FakeEncoder()))


def _chunk(chunk_id: str, text: str, metadata: dict | None = None) -> VectorSearchResult:
    return VectorSearchResult(id=chunk_id, score=0.5, text=text, metadata=metadata or {})


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #
def test_count_tokens() -> None:
    tokenizer = _tokenizer()
    assert tokenizer.count_tokens("a b c") == 3
    assert tokenizer.count_tokens("") == 0
    assert tokenizer.count_tokens("one") == 1


def test_truncate_keeps_short_text() -> None:
    assert _tokenizer().truncate("a b c", 5) == "a b c"


def test_truncate_cuts_to_budget() -> None:
    assert _tokenizer().truncate("a b c d e", 3) == "a b c"


def test_truncate_zero_budget_returns_empty() -> None:
    assert _tokenizer().truncate("a", 0) == ""


def test_truncate_empty_text_returns_empty() -> None:
    assert _tokenizer().truncate("", 5) == ""


def test_truncate_negative_max_tokens_raises() -> None:
    with pytest.raises(ValidationError):
        _tokenizer().truncate("a b", -1)


def test_encoder_loaded_lazily_and_cached() -> None:
    calls: list[str] = []

    def _factory() -> _FakeEncoder:
        calls.append("load")
        return _FakeEncoder()

    tokenizer = Tokenizer(
        Settings(),
        structlog.get_logger("test_prompts"),
        encoder_factory=_factory,
    )
    assert calls == []  # construction must not touch the encoder

    tokenizer.count_tokens("hi")
    tokenizer.count_tokens("there")
    assert calls == ["load"]  # loaded once, then cached


def test_encoder_load_failure_raises() -> None:
    def _boom() -> _FakeEncoder:
        raise RuntimeError("no encoder")

    tokenizer = Tokenizer(
        Settings(),
        structlog.get_logger("test_prompts"),
        encoder_factory=_boom,
    )
    with pytest.raises(ExternalServiceError):
        tokenizer.count_tokens("hi")


# --------------------------------------------------------------------------- #
# PromptBuilder
# --------------------------------------------------------------------------- #
def test_prompt_structure_is_deterministic() -> None:
    chunks = [
        _chunk("c0", "alpha", {"source_name": "guide.md", "page": 1, "section": "Intro"}),
        _chunk("c1", "beta", {"page": 2}),
    ]
    prompt = _builder().build("hello", chunks)
    assert prompt.system == SYSTEM_INSTRUCTIONS
    assert prompt.user == (
        "Answer the question using the numbered context below. Cite sources as [n].\n\n"
        "Context:\n"
        "[1] (guide.md, p.1, §Intro)\nalpha\n"
        "[2] (p.2)\nbeta\n"
        "Question: hello"
    )
    assert prompt.used_chunks == 2
    assert prompt.total_chunks == 2


def test_budget_packing_cuts_lowest_ranked_first() -> None:
    chunks = [
        _chunk("c0", "a b c d e"),
        _chunk("c1", "f g h"),
        _chunk("c2", "i j"),
    ]
    prompt = _builder(max_context_tokens=25).build("q", chunks)
    assert prompt.used_chunks == 2
    assert prompt.total_chunks == 3
    assert "[1]" in prompt.user
    assert "[2]" in prompt.user
    assert "[3]" not in prompt.user  # lowest-ranked chunk is the one cut


def test_generous_budget_keeps_all_chunks() -> None:
    chunks = [_chunk(f"c{i}", f"word {i}") for i in range(5)]
    prompt = _builder().build("q", chunks)
    assert prompt.used_chunks == 5
    assert prompt.total_chunks == 5


def test_oversized_chunk_is_skipped_not_blocking() -> None:
    # The first chunk is huge and cannot fit, but a later small chunk can.
    chunks = [
        _chunk("big", " ".join(f"w{i}" for i in range(50))),
        _chunk("small", "fit me"),
    ]
    prompt = _builder(max_context_tokens=20).build("q", chunks)
    assert prompt.used_chunks == 1
    assert "w0" not in prompt.user  # the oversized chunk's text is absent
    assert "fit me" in prompt.user  # the smaller chunk behind it still fits


def test_empty_chunks_produce_question_only() -> None:
    prompt = _builder().build("hello", [])
    assert prompt.used_chunks == 0
    assert prompt.total_chunks == 0
    assert "Context:" not in prompt.user
    assert prompt.user.endswith("Question: hello")


def test_empty_query_raises() -> None:
    with pytest.raises(ValidationError):
        _builder().build("   ", [])


def test_budget_below_query_raises() -> None:
    with pytest.raises(ValidationError):
        _builder(max_context_tokens=1).build("a very long question", [])


def test_max_context_tokens_override_is_respected() -> None:
    chunks = [_chunk(f"c{i}", "aa bb cc") for i in range(3)]
    prompt = _builder().build("q", chunks, max_context_tokens=15)
    # fixed = 14 tokens (header + question), so only 1 token remains — too few
    # for a block; no chunk fits.
    assert prompt.used_chunks == 0


# --------------------------------------------------------------------------- #
# format_source
# --------------------------------------------------------------------------- #
def test_format_source_prefers_source_name() -> None:
    metadata = {"source_name": "guide.md", "document_id": "doc-1", "page": 4, "section": "Setup"}
    assert format_source(metadata) == "guide.md, p.4, §Setup"


def test_format_source_falls_back_to_document_id() -> None:
    assert format_source({"document_id": "doc-1"}) == "doc-1"


def test_format_source_empty_metadata() -> None:
    assert format_source({}) == ""


def test_format_source_page_only() -> None:
    assert format_source({"page": 3}) == "p.3"
