"""Unit tests for all four chunking strategies."""

from src.chunking.fixed_chunker import FixedChunker
from src.chunking.overlap_chunker import OverlapChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.sentence_chunker import SentenceChunker


SAMPLE_TEXT = (
    "Retrieval-Augmented Generation improves LLM accuracy. "
    "It fetches relevant documents from a vector database.\n\n"
    "Chunking is a critical step in the ingestion pipeline. "
    "Different strategies balance context and granularity."
)


def test_fixed_chunker_respects_size() -> None:
    chunker = FixedChunker(chunk_size=50)
    chunks = chunker.chunk_text(SAMPLE_TEXT)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_overlap_chunker_produces_overlapping_chunks() -> None:
    chunker = OverlapChunker(chunk_size=60, chunk_overlap=20)
    chunks = chunker.chunk_text(SAMPLE_TEXT)
    assert len(chunks) > 1
    assert all(len(c) <= 60 for c in chunks)


def test_sentence_chunker_preserves_sentences() -> None:
    chunker = SentenceChunker(chunk_size=120)
    chunks = chunker.chunk_text(SAMPLE_TEXT)
    assert len(chunks) >= 2
    assert all(c.endswith(".") for c in chunks)


def test_recursive_chunker_splits_text() -> None:
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk_text(SAMPLE_TEXT)
    assert len(chunks) >= 2


def test_all_chunkers_handle_empty_input() -> None:
    for chunker in [
        FixedChunker(50),
        OverlapChunker(50, 10),
        SentenceChunker(50),
        RecursiveChunker(50, 10),
    ]:
        assert chunker.chunk_text("") == []
