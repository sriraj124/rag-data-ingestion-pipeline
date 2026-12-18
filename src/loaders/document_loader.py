"""Document loader for reading .txt and .pdf files into a unified format."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pypdf import PdfReader


@dataclass
class Document:
    """Represents a loaded document (or page) with its text and metadata."""

    text: str
    metadata: dict = field(default_factory=dict)


def load_txt(file_path: Path) -> List[Document]:
    """Load a plain text (.txt) file into a list containing one Document."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    return [
        Document(
            text=text,
            metadata={"source": file_path.name, "file_type": "txt", "page": 1},
        )
    ]


def load_pdf(file_path: Path) -> List[Document]:
    """Load a PDF (.pdf) file page by page into a list of Documents."""
    reader = PdfReader(str(file_path))
    documents: List[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "source": file_path.name,
                        "file_type": "pdf",
                        "page": page_num,
                    },
                )
            )
    return documents


def load_documents(data_dir: Path) -> List[Document]:
    """Load all .txt and .pdf files from the given directory."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents: List[Document] = []
    for file_path in sorted(data_dir.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            documents.extend(load_txt(file_path))
        elif suffix == ".pdf":
            documents.extend(load_pdf(file_path))

    return documents
