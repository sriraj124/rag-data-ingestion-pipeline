"""Base classes and data structures for text chunkers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List

from src.loaders.document_loader import Document


@dataclass
class Chunk:
    """Represents a single text chunk with its metadata and unique ID."""

    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""


class BaseChunker(ABC):
    """Abstract base class for all chunking strategies."""

    name: str = "base"

    @abstractmethod
    def chunk_text(self, text: str) -> List[str]:
        """Split a single text string into a list of chunk strings."""

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Split a list of Documents into Chunk objects with preserved metadata."""
        all_chunks: List[Chunk] = []
        for doc_idx, doc in enumerate(documents):
            pieces = self.chunk_text(doc.text)
            for chunk_idx, piece in enumerate(pieces):
                if not piece.strip():
                    continue
                meta = dict(doc.metadata)
                meta["strategy"] = self.name
                meta["chunk_index"] = chunk_idx
                source = meta.get("source", f"doc_{doc_idx}")
                page = meta.get("page", 1)
                chunk_id = f"{self.name}_{source}_p{page}_c{chunk_idx}"
                all_chunks.append(Chunk(text=piece, metadata=meta, chunk_id=chunk_id))
        return all_chunks
