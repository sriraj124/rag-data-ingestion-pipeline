"""Sentence-based chunking strategy using NLTK."""

from typing import List

import nltk

from src.chunking.base_chunker import BaseChunker


def _ensure_punkt() -> None:
    """Download NLTK punkt_tab tokenizer if not already present."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


class SentenceChunker(BaseChunker):
    """Groups complete sentences up to `chunk_size` characters without breaking sentences."""

    name = "sentence"

    def __init__(self, chunk_size: int = 500) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        _ensure_punkt()

    def chunk_text(self, text: str) -> List[str]:
        if not text:
            return []

        sentences = nltk.sent_tokenize(text)
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_length = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            added_len = len(sentence) + (1 if current_chunk else 0)
            if current_chunk and current_length + added_len > self.chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_length = len(sentence)
            else:
                current_chunk.append(sentence)
                current_length += added_len

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks
