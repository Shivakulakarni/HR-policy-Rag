"""Step 2: chop documents into small, searchable chunks with citation metadata."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from hr_assistant import config
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def split_into_chunks(documents):
    """Split documents into overlapping chunks and index each chunk."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))
    return chunks
