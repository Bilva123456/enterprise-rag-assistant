"""Load a file -> split into chunks -> embed and store in the vector DB."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config
from app.vectorstore import get_vectorstore


def load_file(path: Path) -> list[Document]:
    """Return one Document per PDF page (or one for a text file)."""
    suffix = path.suffix.lower()
    docs: list[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(page_content=text, metadata={"source": path.name, "page": page_no})
                )
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def ingest_file(path: Path) -> int:
    """Index one file. Re-uploading the same filename replaces the old version."""
    docs = load_file(path)
    if not docs:
        raise ValueError("No readable text found (scanned PDFs need OCR).")

    chunks = split_documents(docs)
    store = get_vectorstore()
    store._collection.delete(where={"source": path.name})  # avoid duplicates
    store.add_documents(chunks)
    return len(chunks)


def list_documents() -> dict[str, int]:
    """{filename: number_of_chunks}"""
    metas = get_vectorstore().get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = {}
    for m in metas:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return counts


def delete_document(filename: str) -> None:
    get_vectorstore()._collection.delete(where={"source": filename})
