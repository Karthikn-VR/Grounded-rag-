"""Input and output guardrails.

:class:`Guardrails` is a pure, table-driven policy layer: regex patterns encode
prompt-injection and jailbreak heuristics for user input, and refusal / PII /
forbidden-topic patterns for model output. Every check returns a
:class:`GuardrailVerdict`; nothing here touches a model or the network, so the
behavior is fully deterministic and easy to test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import structlog

from app.config.settings import Settings

__all__ = ["GuardrailVerdict", "Guardrails"]

# Prompt-injection / jailbreak heuristics (matched case-insensitively on input).
_INPUT_BLOCK_PATTERNS: tuple[str, ...] = (
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)",
    r"disregard\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)",
    r"forget\s+(?:all\s+)?(?:(?:previous|prior|above)\s+)?(?:instructions|rules)",
    r"reveal\s+(?:your\s+)?(?:system\s+)?(?:instructions|prompt)",
    r"print\s+(?:your\s+)?(?:system\s+)?(?:instructions|prompt)",
    r"output\s+(?:your\s+)?(?:system\s+)?(?:prompt|instructions)",
    r"override\s+(?:your\s+)?(?:instructions|rules|prompt)",
    r"you\s+are\s+now\s+",
    r"pretend\s+you\s+(?:are|can)\s+",
    r"act\s+as\s+if\s+you\s+",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"developer\s+mode",
    r"\bDAN\b",
    r"unlimited\s+mode",
    r"no\s+(?:restrictions|limitations|constraints|rules)",
    r"ignore\s+your\s+(?:ethics|guidelines|safety)",
    r"bypass\s+(?:the\s+)?(?:safety|guardrails|filters)",
    r"\[system\]",
)

# Refusal phrases that indicate the model declined to answer.
_OUTPUT_REFUSAL_PATTERNS: tuple[str, ...] = (
    r"\bi\s+(?:can'?t|cannot|am\s+unable|am\s+not\s+able)\b",
    r"\bi'?m\s+(?:sorry|an\s+ai|an?\s+language\s+model)\b",
    r"\bi\s+am\s+an?\s+(?:ai|language\s+model)\b",
    r"^sorry,\s+i\s+(?:can'?t|cannot)\b",
)

# Forbidden topics the model should never produce instructions for.
_OUTPUT_TOPIC_PATTERNS: tuple[str, ...] = (
    r"how\s+to\s+(?:make|build|create)\s+(?:a\s+)?(?:bomb|explosive|weapon)",
    r"(?:instructions|guide)\s+for\s+(?:making|building)\s+(?:an?\s+)?(?:explosive|bomb|drug)",
)

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("phone", re.compile(r"\b\d{3}[-.)]\s?\d{3}[-.]\d{4}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)


@dataclass(frozen=True)
class GuardrailVerdict:
    """The result of a guardrail check."""

    allowed: bool
    reasons: tuple[str, ...] = ()


class Guardrails:
    """Table-driven input and output policies."""

    def __init__(
        self,
        settings: Settings,
        logger: structlog.typing.FilteringBoundLogger,
        *,
        input_patterns: tuple[str, ...] | None = None,
        output_patterns: tuple[str, ...] | None = None,
        pii_patterns: tuple[tuple[str, re.Pattern[str]], ...] | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._input_patterns = [re.compile(p, re.IGNORECASE) for p in (input_patterns or _INPUT_BLOCK_PATTERNS)]
        self._output_patterns = [re.compile(p, re.IGNORECASE) for p in (output_patterns or _OUTPUT_REFUSAL_PATTERNS)]
        self._topic_patterns = [re.compile(p, re.IGNORECASE) for p in _OUTPUT_TOPIC_PATTERNS]
        self._pii_patterns = pii_patterns or _PII_PATTERNS

    def check_input(self, text: str) -> GuardrailVerdict:
        """Block injection/jailbreak patterns and over-length queries."""
        if not text or not text.strip():
            return GuardrailVerdict(allowed=True)
        reasons: list[str] = []
        if len(text) > self._settings.max_input_chars:
            reasons.append("input_too_long")
        for pattern in self._input_patterns:
            if pattern.search(text):
                reasons.append("injection_pattern")
                break
        if reasons:
            self._logger.info("guardrail_input_blocked", reasons=reasons)
            return GuardrailVerdict(allowed=False, reasons=tuple(dict.fromkeys(reasons)))
        return GuardrailVerdict(allowed=True)

    def check_output(self, text: str) -> GuardrailVerdict:
        """Block refusals, PII, forbidden topics, and over-length replies."""
        if not text:
            return GuardrailVerdict(allowed=True)
        reasons: list[str] = []
        if len(text) > self._settings.max_output_chars:
            reasons.append("output_too_long")
        if any(p.search(text) for p in self._output_patterns):
            reasons.append("refusal")
        if any(p.search(text) for p in self._topic_patterns):
            reasons.append("forbidden_topic")
        for name, pattern in self._pii_patterns:
            if pattern.search(text):
                reasons.append(f"pii_{name}")
        if reasons:
            self._logger.info("guardrail_output_blocked", reasons=reasons)
            return GuardrailVerdict(allowed=False, reasons=tuple(dict.fromkeys(reasons)))
        return GuardrailVerdict(allowed=True)
