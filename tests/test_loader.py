"""Unit tests for document loading."""

from pathlib import Path

from src.loaders.document_loader import load_documents, load_txt


def test_load_txt(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("Hello RAG world.", encoding="utf-8")

    docs = load_txt(sample)
    assert len(docs) == 1
    assert docs[0].text == "Hello RAG world."
    assert docs[0].metadata["source"] == "sample.txt"
    assert docs[0].metadata["file_type"] == "txt"


def test_load_empty_txt_returns_empty(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n  ", encoding="utf-8")
    assert load_txt(empty) == []


def test_load_documents_from_sample_dir() -> None:
    sample_dir = Path("data/sample_docs")
    docs = load_documents(sample_dir)
    assert len(docs) >= 2
    assert all(doc.text.strip() for doc in docs)
