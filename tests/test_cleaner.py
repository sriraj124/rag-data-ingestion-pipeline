"""Unit tests for text cleaning utilities."""

from src.loaders.document_loader import Document
from src.preprocessing.text_cleaner import clean_documents, clean_text


def test_clean_text_normalizes_whitespace_and_newlines() -> None:
    raw = "Hello   world!\r\n\r\n\r\nThis\thas\u00a0extra   spaces.  "
    cleaned = clean_text(raw)
    assert cleaned == "Hello world!\n\nThis has extra spaces."


def test_clean_documents_filters_empty_docs() -> None:
    docs = [
        Document(text="  Valid   text  ", metadata={"source": "a.txt"}),
        Document(text="   \n\n  ", metadata={"source": "b.txt"}),
    ]
    cleaned = clean_documents(docs)
    assert len(cleaned) == 1
    assert cleaned[0].text == "Valid text"
    assert cleaned[0].metadata["source"] == "a.txt"
