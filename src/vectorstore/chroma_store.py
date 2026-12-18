"""ChromaDB vector store manager with isolated collections and safe reset."""

from pathlib import Path
from typing import Dict, List

import chromadb

from src.chunking.base_chunker import Chunk


class ChromaVectorStore:
    """Manages local persistent ChromaDB collections per chunking strategy."""

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    def get_or_create_collection(self, collection_name: str, reset: bool = False):
        """Get an existing collection, or optionally reset it when explicitly requested."""
        existing_names = [c.name for c in self.client.list_collections()]
        if reset and collection_name in existing_names:
            self.client.delete_collection(name=collection_name)

        return self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ingest_chunks(
        self,
        collection_name: str,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        reset: bool = False,
    ) -> int:
        """Store chunks and their embeddings in the target collection.

        If the collection already contains data and `reset` is False, skips ingestion
        to avoid accidentally overwriting or duplicating existing data.
        """
        collection = self.get_or_create_collection(collection_name, reset=reset)
        if collection.count() > 0 and not reset:
            return collection.count()

        if not chunks:
            return 0

        collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=embeddings,
        )
        return collection.count()

    def query(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int = 3,
    ) -> List[Dict]:
        """Query a collection and return top-k results with cosine similarity."""
        collection = self.get_or_create_collection(collection_name, reset=False)
        if collection.count() == 0:
            return []

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        formatted: List[Dict] = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        for doc, meta, dist in zip(docs, metas, dists):
            formatted.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "cosine_similarity": round(1.0 - float(dist), 4),
                }
            )
        return formatted
