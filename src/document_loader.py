"""Document loader for PDF, TXT, and JSONL source files."""

import json
import logging
from pathlib import Path
from typing import List, Optional
import pymupdf
from langchain_core.documents import Document

from src.config import EDITIONS

logger = logging.getLogger(__name__)


def normalize_doc_id(path: Path) -> str:
    """Normalize file stem into a standardized doc_id matching benchmark metadata."""
    stem = path.stem.lower().replace("_", "-").replace(" ", "-")
    if "rag-architect" in stem:
        return "rag-architect-pdf"
    return stem


def extract_metadata(doc_id: str, source_name: str, page: int, file_type: str) -> dict:
    """Build standardized metadata dictionary for a document page."""
    edition_info = EDITIONS.get(doc_id, {"version": "1.0", "year": 2026, "latest": True})
    return {
        "doc_id": doc_id,
        "source": source_name,
        "page": page,
        "year": edition_info.get("year", 2026),
        "version": edition_info.get("version", "1.0"),
        "latest": edition_info.get("latest", True),
        "file_type": file_type,
    }


def load_pdf(path: Path) -> List[Document]:
    """Extract text page by page from a PDF file using PyMuPDF."""
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    doc_id = normalize_doc_id(path)
    documents = []

    try:
        pdf_doc = pymupdf.open(str(path))
    except Exception as e:
        raise ValueError(f"Failed to open PDF file '{path.name}': {e}") from e

    try:
        for page_num in range(len(pdf_doc)):
            page = pdf_doc[page_num]
            text = page.get_text()
            # Preserve page even if minimal text so page numbering stays consistent
            meta = extract_metadata(doc_id, path.name, page=page_num + 1, file_type="pdf")
            documents.append(Document(page_content=text, metadata=meta))
    finally:
        pdf_doc.close()

    if not documents or all(not d.page_content.strip() for d in documents):
        logger.warning(f"PDF '{path.name}' contains no extractable text.")

    return documents


def load_txt(path: Path) -> List[Document]:
    """Read a text file with UTF-8 encoding and attach standardized metadata."""
    if not path.exists():
        raise FileNotFoundError(f"TXT file not found: {path}")

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Fallback with error replacement
        text = path.read_text(encoding="utf-8", errors="replace")

    if not text.strip():
        raise ValueError(f"TXT file '{path.name}' is empty.")

    doc_id = normalize_doc_id(path)
    meta = extract_metadata(doc_id, path.name, page=1, file_type="txt")
    return [Document(page_content=text, metadata=meta)]


def load_jsonl(path: Path) -> List[Document]:
    """Parse extracted pages from JSONL format."""
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    doc_id = normalize_doc_id(path)
    documents = []
    lines = path.read_text(encoding="utf-8").splitlines()

    for idx, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            content = entry.get("page_content", "")
            file_meta = entry.get("metadata", {})
            page = file_meta.get("page", idx)
            meta = extract_metadata(doc_id, path.name, page=page, file_type="jsonl")
            documents.append(Document(page_content=content, metadata=meta))
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON on line {idx} of '{path.name}': {e}") from e

    return documents


def load_file(path: Path | str) -> List[Document]:
    """Load a single document based on its file extension."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(path)
    elif ext == ".txt":
        return load_txt(path)
    elif ext == ".jsonl":
        return load_jsonl(path)
    else:
        raise ValueError(f"Unsupported document format: '{ext}'. Supported: .pdf, .txt, .jsonl")


def load_documents(data_dir: Path | str = "data/raw") -> List[Document]:
    """
    Scan data/raw directory (including pdfs/, text/, and extracted/ subfolders)
    and load all valid source documents without duplicates.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")

    supported_extensions = {".pdf", ".txt", ".jsonl"}
    all_files = [f for f in sorted(root.rglob("*")) if f.is_file() and f.suffix.lower() in supported_extensions]

    documents = []
    loaded_sources = set()

    for file_path in all_files:
        if file_path.name in loaded_sources:
            logger.info(f"Skipping duplicate source file: {file_path.name}")
            continue

        try:
            pages = load_file(file_path)
            documents.extend(pages)
            loaded_sources.add(file_path.name)
            logger.info(f"Loaded '{file_path.name}' ({len(pages)} page(s))")
        except Exception as e:
            logger.error(f"Error loading '{file_path.name}': {e}")
            raise

    return documents

