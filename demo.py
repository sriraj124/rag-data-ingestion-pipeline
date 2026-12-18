"""Interactive, read-only demonstration of the RAG Data Ingestion Pipeline.

Run with:
    python demo.py
"""

import json

from src import config
from src.chunking.fixed_chunker import FixedChunker
from src.chunking.overlap_chunker import OverlapChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.sentence_chunker import SentenceChunker
from src.embeddings.embedder import Embedder
from src.evaluation.comparator import is_chunk_relevant
from src.loaders.document_loader import load_documents
from src.preprocessing.text_cleaner import clean_documents
from src.vectorstore.chroma_store import ChromaVectorStore


def _section(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_demo() -> None:
    # 1 & 2. Document Loading
    _section("STAGE 1: Document Loading (src/loaders/document_loader.py)")
    raw_docs = load_documents(config.DATA_DIR)
    print(f"Input directory : {config.DATA_DIR}")
    print(f"Documents found : {[d.metadata.get('source') for d in raw_docs]}")
    if raw_docs:
        preview = raw_docs[0].text[:200].replace("\n", "\\n")
        print(f"Extracted text preview ({raw_docs[0].metadata.get('source')}):")
        print(f"  \"{preview}...\"")

    # 3. Text Cleaning
    _section("STAGE 2: Text Cleaning (src/preprocessing/text_cleaner.py)")
    cleaned_docs = clean_documents(raw_docs)
    if cleaned_docs:
        preview = cleaned_docs[0].text[:200].replace("\n", "\\n")
        print(f"Cleaned text preview ({cleaned_docs[0].metadata.get('source')}):")
        print(f"  \"{preview}...\"")

    # 4, 5, 6, 7. Chunking Strategies
    _section("STAGE 3: Chunking Strategies (src/chunking/*.py)")
    chunkers = [
        FixedChunker(chunk_size=config.CHUNK_SIZE),
        OverlapChunker(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP),
        SentenceChunker(chunk_size=config.CHUNK_SIZE),
        RecursiveChunker(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP),
    ]

    all_strategy_chunks = {}
    for chunker in chunkers:
        chunks = chunker.chunk_documents(cleaned_docs)
        all_strategy_chunks[chunker.name] = chunks
        print(f"\n--- Strategy: {chunker.name.upper()} (Total chunks: {len(chunks)}) ---")
        for c in chunks[:3]:
            snippet = c.text[:110].replace("\n", " ")
            print(f"  ID: {c.chunk_id} | Length: {len(c.text)} chars")
            print(f"      Text: \"{snippet}...\"")

    # 7. Example overlap between consecutive chunks (using OverlapChunker)
    overlap_chunks = all_strategy_chunks["overlap"]
    if len(overlap_chunks) >= 2:
        c1_tail = overlap_chunks[0].text[-config.CHUNK_OVERLAP :]
        c2_head = overlap_chunks[1].text[: config.CHUNK_OVERLAP]
        print("\n--- Example Overlap (OverlapChunker: Chunk 0 tail vs Chunk 1 head) ---")
        print(f"  Chunk 0 last {config.CHUNK_OVERLAP} chars : \"{c1_tail.replace(chr(10), ' ')}\"")
        print(f"  Chunk 1 first {config.CHUNK_OVERLAP} chars: \"{c2_head.replace(chr(10), ' ')}\"")

    # 8. Embedding Generation
    _section("STAGE 4: Embedding Generation (src/embeddings/embedder.py)")
    embedder = Embedder(model_name=config.EMBEDDING_MODEL)
    sample_text = overlap_chunks[0].text if overlap_chunks else "Sample RAG text"
    sample_vec = embedder.embed_query(sample_text)
    print(f"Embedding Model : {config.EMBEDDING_MODEL}")
    print(f"Vector Dimension: {len(sample_vec)}")
    print(f"Vector Preview  : {[round(x, 4) for x in sample_vec[:8]]} ...")

    # 9. ChromaDB Collections (Read-Only check, no reset)
    _section("STAGE 5: ChromaDB Storage (src/vectorstore/chroma_store.py)")
    store = ChromaVectorStore(persist_dir=config.CHROMA_PERSIST_DIR)
    for strategy_name, col_name in config.STRATEGY_COLLECTIONS.items():
        col = store.get_or_create_collection(col_name, reset=False)
        print(f"  Strategy '{strategy_name:9s}' -> Collection '{col_name:13s}' | Stored records: {col.count()}")

    # 10, 11, 12. Retrieval, Cosine Similarity, and Precision@3
    _section("STAGE 6: Retrieval & Precision@3 Evaluation (src/evaluation/comparator.py)")
    queries = json.loads(config.EVAL_QUERIES_PATH.read_text(encoding="utf-8"))
    example = queries[0]
    print(f"Example Query   : \"{example['query']}\"")
    print(f"Relevant Source : {example['relevant_source']}")
    print(f"Answer-Bearing  : \"{example['answer_bearing_text']}\"")

    q_emb = embedder.embed_query(example["query"])
    results = store.query(config.STRATEGY_COLLECTIONS["overlap"], q_emb, top_k=config.TOP_K)

    labels = []
    print("\nTop-3 Retrieved Chunks (from 'rag_overlap'):")
    for rank, res in enumerate(results, start=1):
        label = is_chunk_relevant(res, example["relevant_source"], example["answer_bearing_text"])
        labels.append(label)
        snippet = res["text"][:100].replace("\n", " ")
        print(f"  Rank {rank} | Cosine Sim: {res['cosine_similarity']:.4f} | Relevant: {label} | Source: {res['metadata'].get('source')}")
        print(f"         \"{snippet}...\"")

    precision_at_3 = sum(labels) / config.TOP_K if config.TOP_K else 0.0
    print(f"\nPrecision@3 Calculation: {sum(labels)} / {config.TOP_K} = {precision_at_3:.4f}")


if __name__ == "__main__":
    run_demo()
