"""Main entry point for the RAG Data Ingestion Pipeline."""

import argparse

from src import config
from src.chunking.fixed_chunker import FixedChunker
from src.chunking.overlap_chunker import OverlapChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.sentence_chunker import SentenceChunker
from src.embeddings.embedder import Embedder
from src.evaluation.comparator import evaluate_strategy, format_comparison_table
from src.loaders.document_loader import load_documents
from src.preprocessing.text_cleaner import clean_documents
from src.vectorstore.chroma_store import ChromaVectorStore


def run_pipeline(reset: bool = False) -> None:
    """Execute the end-to-end RAG ingestion and chunking comparison pipeline."""
    print(f"Loading documents from: {config.DATA_DIR}")
    raw_docs = load_documents(config.DATA_DIR)
    cleaned_docs = clean_documents(raw_docs)
    print(f"Loaded and cleaned {len(cleaned_docs)} document(s).")

    print(f"Loading shared embedding model: {config.EMBEDDING_MODEL}")
    embedder = Embedder(model_name=config.EMBEDDING_MODEL)
    store = ChromaVectorStore(persist_dir=config.CHROMA_PERSIST_DIR)

    chunkers = [
        FixedChunker(chunk_size=config.CHUNK_SIZE),
        OverlapChunker(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP),
        SentenceChunker(chunk_size=config.CHUNK_SIZE),
        RecursiveChunker(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP),
    ]

    evaluation_results = []
    for chunker in chunkers:
        collection_name = config.STRATEGY_COLLECTIONS[chunker.name]
        chunks = chunker.chunk_documents(cleaned_docs)
        texts = [c.text for c in chunks]
        embeddings = embedder.embed_texts(texts)

        stored_count = store.ingest_chunks(
            collection_name=collection_name,
            chunks=chunks,
            embeddings=embeddings,
            reset=reset,
        )
        print(f"[{chunker.name}] Chunks generated: {len(chunks)} | Stored in '{collection_name}': {stored_count}")

        metrics = evaluate_strategy(
            strategy_name=chunker.name,
            collection_name=collection_name,
            chunks=chunks,
            store=store,
            embedder=embedder,
            eval_queries_path=config.EVAL_QUERIES_PATH,
            top_k=config.TOP_K,
        )
        evaluation_results.append(metrics)

    print("\n=== Chunking Strategy Comparison ===\n")
    print(format_comparison_table(evaluation_results, top_k=config.TOP_K))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG Data Ingestion & Chunking Comparison")
    parser.add_argument(
        "--reset",
        action="store_true",
        default=config.RESET_COLLECTIONS,
        help="Reset existing ChromaDB collections before ingesting.",
    )
    args = parser.parse_args()
    run_pipeline(reset=args.reset)
