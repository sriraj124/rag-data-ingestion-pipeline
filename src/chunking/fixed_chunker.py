"""Fixed-size chunking strategy."""

from typing import List

from src.chunking.base_chunker import BaseChunker


class FixedChunker(BaseChunker):
    """Splits text into uniform, non-overlapping blocks of `chunk_size` characters."""

    name = "fixed"

    def __init__(self, chunk_size: int = 500) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size

    def chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        return [
            text[i : i + self.chunk_size].strip()
            for i in range(0, len(text), self.chunk_size)
            if text[i : i + self.chunk_size].strip()
        ]
