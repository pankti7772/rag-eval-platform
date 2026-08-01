import os
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None


def read_file_content(file_path: str) -> str:
    """Read plain text from .txt, .md, or .pdf files."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        if PdfReader is None:
            raise ImportError("Please install PyPDF2 or pypdf to parse PDF files.")
        reader = PdfReader(file_path)
        text_pages = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_pages.append(f"--- Page {i+1} ---\n{page_text}")
        return "\n\n".join(text_pages)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def chunk_text(
    text: str,
    source_name: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """Split text into overlapping chunks and wrap in LangChain Document objects."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts = splitter.split_text(text)
    documents = []
    for idx, t in enumerate(texts):
        doc = Document(
            page_content=t.strip(),
            metadata={
                "source": source_name,
                "chunk_index": idx,
                "total_chunks": len(texts),
            },
        )
        documents.append(doc)
    return documents


def load_and_chunk_file(
    file_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """Load a file from disk and return chunked Document objects."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    source_name = os.path.basename(file_path)
    text = read_file_content(file_path)
    return chunk_text(text, source_name=source_name, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
