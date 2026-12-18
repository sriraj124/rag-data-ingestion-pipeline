"""Wrapper around sentence-transformers for local embedding generation."""

from typing import List

from sentence_transformers import SentenceTransformer


class Embedder:
    """Generates dense vector embeddings using a local HuggingFace model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of text strings into float vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a single search query string."""
        embedding = self.model.encode([query], convert_to_numpy=True)[0]
        return embedding.tolist()
