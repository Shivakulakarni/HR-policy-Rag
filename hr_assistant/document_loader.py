"""Step 1: load single or multi-format HR documents (.txt, .md, .pdf, .docx)."""

import hashlib
import os
from datetime import datetime, timezone

# pyrefly: ignore [missing-import]
from docx import Document as DocxDocument
# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
# pyrefly: ignore [missing-import]
from pypdf import PdfReader

from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def compute_file_hash(file_path: str) -> str:
    """Return the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _source_label(file_path: str, base_dir: str | None) -> str:
    if base_dir:
        try:
            rel = os.path.relpath(os.path.abspath(file_path), os.path.abspath(base_dir))
            if not rel.startswith(".."):
                return rel.replace("\\", "/")
        except ValueError:
            pass
    return os.path.basename(file_path)


def _load_docx(file_path: str) -> str:
    doc = DocxDocument(file_path)
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def load_file(file_path: str, base_dir: str = config.DATA_DIR) -> list[Document]:
    """Load a .txt, .md, .pdf, or .docx file with source/hash/timestamp metadata."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}' for '{file_path}'")

    file_hash = compute_file_hash(file_path)
    source = _source_label(file_path, base_dir)
    file_name = os.path.basename(file_path)
    ingested_at = datetime.now(timezone.utc).isoformat()
    base_meta = {
        "source": source,
        "file_name": file_name,
        "file_hash": file_hash,
        "ingested_at": ingested_at,
    }

    documents: list[Document] = []
    if ext == ".pdf":
        reader = PdfReader(file_path)
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(Document(page_content=text, metadata={**base_meta, "page": page_idx}))
    elif ext == ".docx":
        text = _load_docx(file_path).strip()
        if text:
            documents.append(Document(page_content=text, metadata={**base_meta, "page": None}))
    else:
        loaded = TextLoader(file_path, encoding="utf-8").load()
        for doc in loaded:
            if doc.page_content.strip():
                documents.append(Document(page_content=doc.page_content, metadata={**base_meta, "page": None}))

    logger.info("Loaded '%s' (%d section/page document(s))", source, len(documents))
    return documents


def load_document(file_path: str = config.DATA_FILE_PATH) -> list[Document]:
    """Backward-compatible helper to load a single document."""
    return load_file(file_path)


def discover_data_files(data_dir: str = config.DATA_DIR) -> list[str]:
    """Return sorted paths for all supported HR documents inside data_dir."""
    if not os.path.isdir(data_dir):
        return []
    discovered: list[str] = []
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            if os.path.splitext(fname)[1].lower() in config.SUPPORTED_EXTENSIONS:
                discovered.append(os.path.join(root, fname))
    return discovered



def load_document(file_path: str = config.DATA_FILE_PATH) -> list[Document]:
    """Backward-compatible helper to load a single document."""
    return load_file(file_path)


def discover_data_files(data_dir: str = config.DATA_DIR) -> list[str]:
    """Return sorted paths for all supported HR documents inside data_dir."""
    if not os.path.isdir(data_dir):
        return []
    discovered: list[str] = []
    for root, dirs, files in os.walk(data_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            if os.path.splitext(fname)[1].lower() in config.SUPPORTED_EXTENSIONS:
                discovered.append(os.path.join(root, fname))
    return discovered