"""Recursive character/separator chunking strategy."""

from typing import List

from src.chunking.base_chunker import BaseChunker


class RecursiveChunker(BaseChunker):
    """Splits text recursively using natural separators to preserve structure."""

    name = "recursive"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: List[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text until all pieces are <= chunk_size."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        parts = text.split(sep)
        if len(parts) == 1:
            return self._split_recursive(text, remaining_seps)

        merged: List[str] = []
        current = ""
        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                if len(part) > self.chunk_size:
                    merged.extend(self._split_recursive(part, remaining_seps))
                    current = ""
                else:
                    current = part
        if current:
            merged.append(current)

        return [m.strip() for m in merged if m.strip()]

    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Prepend trailing characters from the previous chunk for context continuity."""
        if self.chunk_overlap == 0 or len(chunks) <= 1:
            return chunks

        overlapped: List[str] = [chunks[0]]
        for i in range(1, len(chunks)):
            available = self.chunk_size - len(chunks[i]) - 1
            if available <= 0:
                overlapped.append(chunks[i])
                continue
            overlap_len = min(self.chunk_overlap, available)
            prev_tail = chunks[i - 1][-overlap_len:].strip()
            combined = f"{prev_tail} {chunks[i]}".strip() if prev_tail else chunks[i]
            overlapped.append(combined)
        return overlapped

    def chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        base_chunks = self._split_recursive(text, self.separators)
        return self._apply_overlap(base_chunks)
