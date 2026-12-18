"""Compares chunking strategies on chunk statistics and retrieval relevance."""

import json
import re
from pathlib import Path
from typing import Dict, List

from src.chunking.base_chunker import Chunk
from src.embeddings.embedder import Embedder
from src.vectorstore.chroma_store import ChromaVectorStore


def _normalize(text: str) -> str:
    """Normalize text for reliable substring/phrase comparison."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_chunk_relevant(chunk_result: Dict, relevant_source: str, answer_bearing_text: str) -> int:
    """Assign binary relevance label (1 or 0) using source match and answer-bearing text."""
    source = chunk_result.get("metadata", {}).get("source", "")
    if source != relevant_source:
        return 0

    chunk_norm = _normalize(chunk_result.get("text", ""))
    answer_norm = _normalize(answer_bearing_text)

    if answer_norm in chunk_norm:
        return 1

    # Fallback: check if a substantial contiguous phrase (>= 60% of words) appears
    answer_words = answer_norm.split()
    if len(answer_words) >= 4:
        window = max(4, int(len(answer_words) * 0.6))
        for i in range(len(answer_words) - window + 1):
            phrase = " ".join(answer_words[i : i + window])
            if phrase in chunk_norm:
                return 1

    return 0


def compute_chunk_stats(chunks: List[Chunk]) -> Dict:
    """Compute chunk count and character length statistics."""
    if not chunks:
        return {"count": 0, "min_size": 0, "max_size": 0, "avg_size": 0.0}

    lengths = [len(c.text) for c in chunks]
    return {
        "count": len(chunks),
        "min_size": min(lengths),
        "max_size": max(lengths),
        "avg_size": round(sum(lengths) / len(lengths), 1),
    }


def evaluate_strategy(
    strategy_name: str,
    collection_name: str,
    chunks: List[Chunk],
    store: ChromaVectorStore,
    embedder: Embedder,
    eval_queries_path: Path,
    top_k: int = 3,
) -> Dict:
    """Evaluate a single chunking strategy on chunk stats, Cosine Similarity, and Precision@K."""
    stats = compute_chunk_stats(chunks)
    queries = json.loads(eval_queries_path.read_text(encoding="utf-8"))

    precisions: List[float] = []
    similarities: List[float] = []

    for item in queries:
        q_emb = embedder.embed_query(item["query"])
        results = store.query(collection_name, q_emb, top_k=top_k)

        labels = [
            is_chunk_relevant(res, item["relevant_source"], item["answer_bearing_text"])
            for res in results
        ]
        precision_at_k = sum(labels) / top_k if top_k > 0 else 0.0
        precisions.append(precision_at_k)

        if results:
            avg_sim = sum(r["cosine_similarity"] for r in results) / len(results)
            similarities.append(avg_sim)

    return {
        "strategy": strategy_name,
        "chunk_count": stats["count"],
        "min_size": stats["min_size"],
        "max_size": stats["max_size"],
        "avg_size": stats["avg_size"],
        "mean_precision_at_k": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "mean_cosine_sim": round(sum(similarities) / len(similarities), 4) if similarities else 0.0,
    }


def format_comparison_table(results: List[Dict], top_k: int = 3) -> str:
    """Format evaluation results into a readable markdown/console table."""
    header = (
        f"| Strategy | Chunks | Min Size | Max Size | Avg Size | "
        f"Mean Precision@{top_k} | Mean Cosine Sim |"
    )
    divider = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, divider]
    for r in results:
        rows.append(
            f"| {r['strategy']} | {r['chunk_count']} | {r['min_size']} | "
            f"{r['max_size']} | {r['avg_size']} | "
            f"{r['mean_precision_at_k']:.4f} | {r['mean_cosine_sim']:.4f} |"
        )
    return "\n".join(rows)
