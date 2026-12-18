# RAG Data Ingestion Pipeline

A modular, locally runnable **Retrieval-Augmented Generation (RAG) Data Ingestion Pipeline** in Python that loads `.txt` and `.pdf` documents, cleans text, applies **four chunking strategies**, generates embeddings with `all-MiniLM-L6-v2`, stores them in isolated **ChromaDB** collections, and benchmarks retrieval relevance.

## Architecture

```text
[Raw Files: .txt, .pdf]
         │
         ▼
1. Document Loader       ──► Reads raw text + metadata (source, page)
         │
         ▼
2. Text Cleaner          ──► Normalizes whitespace, newlines, and PDF artifacts
         │
         ▼
3. Chunker (4 Strategies)──► Fixed-Size | Overlapping | Sentence-Based | Recursive
         │
         ▼
4. Embedding Model       ──► Shared all-MiniLM-L6-v2 (384-dim vectors)
         │
         ▼
5. Vector Database       ──► Isolated ChromaDB collections per strategy
         │
         ▼
6. Evaluator             ──► Compares chunk stats, Cosine Similarity, & Precision@3
```

## Chunking Strategies Compared

All strategies use a common target size of **500 characters** (`CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 100`):

1. **Fixed-Size (`fixed`):** Splits strictly every 500 characters. Fast and uniform, but can cut mid-word/sentence.
2. **Overlapping (`overlap`):** Sliding window of 500 characters with 100-character overlap to preserve boundary context.
3. **Sentence-Based (`sentence`):** Uses NLTK `sent_tokenize` to group complete sentences up to ~500 characters without breaking sentences.
4. **Recursive (`recursive`):** Splits by natural separators (`\n\n` → `\n` → `. ` → ` ` → `""`) with 100-character overlap.

## Setup (Python 3.12+)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

Run the full ingestion and comparison pipeline:

```bash
python main.py
```

To reset existing ChromaDB collections and re-ingest from scratch:

```bash
python main.py --reset
```

## Running Tests

```bash
pytest
```
## Project Status

- [x] Document loading and text preprocessing
- [x] Four chunking strategies
- [x] Embedding generation using all-MiniLM-L6-v2
- [x] ChromaDB integration
- [x] Retrieval evaluation
- [x] Unit tests for core modules