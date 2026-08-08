"""Text normalization.

Extracted text from different formats carries inconsistent whitespace, control
characters, and unicode variants. :class:`TextCleaner` applies a fixed, ordered
set of pure steps so downstream phases see one consistent representation.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_KEEP_CONTROL = "\n\t\r"
_CONTROL_CATEGORIES = frozenset({"Cc", "Cf"})

_INLINE_WHITESPACE_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


class TextCleaner:
    """Normalizes raw extracted text into clean, consistent form."""

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Apply NFKC normalization (fullwidth, ligatures, compat forms)."""
        return unicodedata.normalize("NFKC", text)

    @staticmethod
    def strip_control_chars(text: str) -> str:
        """Remove control/format characters while preserving line structure."""
        return "".join(
            ch
            for ch in text
            if ch in _KEEP_CONTROL or unicodedata.category(ch) not in _CONTROL_CATEGORIES
        )

    @staticmethod
    def normalize_newlines(text: str) -> str:
        """Convert CRLF and lone CR to LF."""
        return text.replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def collapse_inline_whitespace(text: str) -> str:
        """Collapse runs of spaces/tabs to a single space."""
        return _INLINE_WHITESPACE_RE.sub(" ", text)

    @staticmethod
    def collapse_blank_lines(text: str) -> str:
        """Collapse 3+ consecutive newlines to a single blank line."""
        return _BLANK_LINES_RE.sub("\n\n", text)

    @staticmethod
    def strip_line_edges(text: str) -> str:
        """Remove trailing whitespace from each line."""
        return "\n".join(line.rstrip() for line in text.split("\n"))

    @staticmethod
    def strip_outer_whitespace(text: str) -> str:
        """Strip leading/trailing whitespace from the whole text."""
        return text.strip()

    def clean(self, text: str) -> str:
        """Apply every normalization step in order."""
        for step in CLEANING_STEPS:
            text = step(text)
        return text


CLEANING_STEPS: tuple[Callable[[str], str], ...] = (
    TextCleaner.normalize_unicode,
    TextCleaner.strip_control_chars,
    TextCleaner.normalize_newlines,
    TextCleaner.collapse_inline_whitespace,
    TextCleaner.collapse_blank_lines,
    TextCleaner.strip_line_edges,
    TextCleaner.strip_outer_whitespace,
)
