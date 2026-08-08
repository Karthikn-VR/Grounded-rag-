"""Document ingestion package.

Public surface: :class:`IngestionPipeline` composes the cleaner, parser, and
metadata extractor over the format loaders to produce :class:`Document`s.
"""

from __future__ import annotations

from app.ingestion.chunker import Chunker
from app.ingestion.cleaner import TextCleaner
from app.ingestion.metadata import MetadataExtractor
from app.ingestion.parser import TextParser
from app.ingestion.pipeline import IngestionPipeline

__all__ = [
    "Chunker",
    "IngestionPipeline",
    "MetadataExtractor",
    "TextCleaner",
    "TextParser",
]
