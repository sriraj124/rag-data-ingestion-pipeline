"""Overlapping (sliding window) chunking strategy."""

from typing import List

from src.chunking.base_chunker import BaseChunker


class OverlapChunker(BaseChunker):
    """Splits text using a sliding window of `chunk_size` with `chunk_overlap`."""

    name = "overlap"

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        step = self.chunk_size - self.chunk_overlap
        chunks: List[str] = []
        for i in range(0, len(text), step):
            piece = text[i : i + self.chunk_size].strip()
            if piece:
                chunks.append(piece)
            if i + self.chunk_size >= len(text):
                break
        return chunks
