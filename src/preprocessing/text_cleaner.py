"""Text cleaning utilities to normalize raw extracted text."""

import re
from typing import List

from src.loaders.document_loader import Document


def clean_text(text: str) -> str:
    """Clean raw text by normalizing whitespace, newlines, and control characters."""
    if not text:
        return ""

    # Replace non-breaking spaces and tabs with regular spaces
    text = text.replace("\u00a0", " ").replace("\t", " ")

    # Normalize Windows/Mac line endings to \n
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Collapse 3+ consecutive newlines into a double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces into a single space
    text = re.sub(r" {2,}", " ", text)

    # Strip leading/trailing spaces on each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


def clean_documents(documents: List[Document]) -> List[Document]:
    """Apply text cleaning to a list of Document objects."""
    cleaned: List[Document] = []
    for doc in documents:
        cleaned_text = clean_text(doc.text)
        if cleaned_text:
            cleaned.append(Document(text=cleaned_text, metadata=dict(doc.metadata)))
    return cleaned
