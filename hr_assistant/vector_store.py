"""Step 4: store and incrementally sync chunk embeddings in Qdrant."""

import atexit
import os
import uuid
from contextlib import contextmanager

# pyrefly: ignore [missing-import]
from langchain_qdrant import QdrantVectorStore
# pyrefly: ignore [missing-import]
from qdrant_client import QdrantClient
# pyrefly: ignore [missing-import]
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, VectorParams

from hr_assistant import chat_store, config
from hr_assistant.document_loader import compute_file_hash, discover_data_files, load_file
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger
from hr_assistant.splitter import split_into_chunks

logger = get_logger(__name__)

_local_client: QdrantClient | None = None


def _close_local_client() -> None:
    """Close local QdrantClient cleanly on interpreter exit."""
    global _local_client
    if _local_client is not None:
        _local_client.close()
        _local_client = None


def _get_local_client() -> QdrantClient:
    """Reuse a single local QdrantClient to avoid folder lock conflicts."""
    global _local_client
    if _local_client is None:
        _local_client = QdrantClient(path=config.QDRANT_PATH)
        atexit.register(_close_local_client)
    return _local_client


def _remote_api_key() -> str | None:
    """Return API key only for HTTPS endpoints to avoid insecure HTTP warnings."""
    if config.QDRANT_URL and config.QDRANT_URL.startswith("https://"):
        return config.QDRANT_API_KEY
    return None


@contextmanager
def _qdrant_client():
    """Yield an active QdrantClient without closing the singleton local client."""
    if config.QDRANT_PATH:
        yield _get_local_client()
        return

    client = QdrantClient(url=config.QDRANT_URL, api_key=_remote_api_key())
    try:
        yield client
    finally:
        client.close()


def ensure_collection(embeddings_model) -> None:
    """Create the Qdrant collection with COSINE distance if it does not exist yet."""
    with _qdrant_client() as client:
        if client.collection_exists(config.QDRANT_COLLECTION_NAME):
            return
        vector_size = len(embeddings_model.embed_query("dimension check"))
        client.create_collection(
            collection_name=config.QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d, COSINE)", config.QDRANT_COLLECTION_NAME, vector_size)


def _open_vector_store(embeddings_model) -> QdrantVectorStore:
    ensure_collection(embeddings_model)
    if config.QDRANT_PATH:
        return QdrantVectorStore(
            client=_get_local_client(),
            collection_name=config.QDRANT_COLLECTION_NAME,
            embedding=embeddings_model,
            validate_embeddings=False,
        )
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings_model,
        url=config.QDRANT_URL,
        api_key=_remote_api_key(),
        collection_name=config.QDRANT_COLLECTION_NAME,
        validate_embeddings=False,
    )


def delete_source_chunks(source: str) -> None:
    """Delete all Qdrant points belonging to the given relative source path."""
    with _qdrant_client() as client:
        if not client.collection_exists(config.QDRANT_COLLECTION_NAME):
            return
        client.delete(
            collection_name=config.QDRANT_COLLECTION_NAME,
            points_selector=Filter(
                must=[FieldCondition(key="metadata.source", match=MatchValue(value=source))]
            ),
        )
    logger.info("Deleted Qdrant chunks for source '%s'", source)


def _chunk_ids(chunks) -> list[str]:
    return [
        str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{c.metadata.get('source')}:{c.metadata.get('file_hash')}:{c.metadata.get('chunk_index')}",
            )
        )
        for c in chunks
    ]


def _relative_source(file_path: str, data_dir: str) -> str:
    return os.path.relpath(os.path.abspath(file_path), os.path.abspath(data_dir)).replace("\\", "/")


def sync_knowledge_base(
    data_dir: str = config.DATA_DIR,
    db_path: str | None = None,
    embeddings_model=None,
) -> dict[str, list[str]]:
    """Incrementally sync all supported documents in data_dir with Qdrant and SQLite manifest."""
    summary: dict[str, list[str]] = {"added": [], "updated": [], "deleted": [], "unchanged": []}
    model = embeddings_model or get_embeddings_model()
    manifest = chat_store.get_knowledge_manifest(db_path=db_path)
    file_paths = discover_data_files(data_dir)
    current_files = {_relative_source(path, data_dir): path for path in file_paths}

    # One-time clean migration if a pre-existing collection exists with an empty manifest.
    if not manifest and current_files and vector_store_exists():
        with _qdrant_client() as client:
            client.delete_collection(config.QDRANT_COLLECTION_NAME)
        logger.info("Cleared unindexed legacy collection '%s' for manifest sync", config.QDRANT_COLLECTION_NAME)

    stale_sources = sorted(set(manifest) - set(current_files))
    file_hashes = {source: compute_file_hash(path) for source, path in current_files.items()}
    changed_sources = [
        source
        for source, fhash in file_hashes.items()
        if not (manifest.get(source) and manifest[source]["file_hash"] == fhash)
    ]

    if not stale_sources and not changed_sources:
        ensure_collection(model)
        summary["unchanged"] = list(current_files.keys())
        logger.info("KB sync complete (all %d document(s) unchanged)", len(summary["unchanged"]))
        return summary

    vector_store = _open_vector_store(model)

    # Remove deleted files from Qdrant and manifest
    for stale_source in stale_sources:
        delete_source_chunks(stale_source)
        chat_store.delete_knowledge_doc(stale_source, db_path=db_path)
        summary["deleted"].append(stale_source)

    # Upsert only new or modified files
    for source, path in current_files.items():
        file_hash = file_hashes[source]
        existing = manifest.get(source)
        if existing and existing["file_hash"] == file_hash:
            summary["unchanged"].append(source)
            continue

        docs = load_file(path, base_dir=data_dir)
        chunks = split_into_chunks(docs)
        if existing:
            delete_source_chunks(source)
            action = "updated"
        else:
            action = "added"

        if chunks:
            vector_store.add_documents(chunks, ids=_chunk_ids(chunks))

        chat_store.upsert_knowledge_doc(
            source=source,
            file_name=os.path.basename(path),
            file_hash=file_hash,
            chunk_count=len(chunks),
            file_size=os.path.getsize(path),
            db_path=db_path,
        )
        summary[action].append(source)

    logger.info(
        "KB sync complete (added=%d, updated=%d, deleted=%d, unchanged=%d)",
        len(summary["added"]),
        len(summary["updated"]),
        len(summary["deleted"]),
        len(summary["unchanged"]),
    )
    return summary


def build_vector_store(chunks):
    """Embed chunks and upload them into the Qdrant collection."""
    logger.info(
        "Embedding %d chunk(s) and uploading to Qdrant collection '%s'...",
        len(chunks),
        config.QDRANT_COLLECTION_NAME,
    )
    embeddings_model = get_embeddings_model()
    vector_store = _open_vector_store(embeddings_model)
    if chunks:
        vector_store.add_documents(chunks)
    logger.info("Uploaded to Qdrant collection '%s'", config.QDRANT_COLLECTION_NAME)
    return vector_store


def load_vector_store(embeddings_model=None):
    """Connect to an existing Qdrant collection."""
    logger.info("Connecting to existing Qdrant collection '%s'", config.QDRANT_COLLECTION_NAME)
    model = embeddings_model or get_embeddings_model()
    return _open_vector_store(model)


def vector_store_exists() -> bool:
    """Check if the Qdrant collection already exists."""
    with _qdrant_client() as client:
        return client.collection_exists(config.QDRANT_COLLECTION_NAME)


def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    """Turn a vector store into a retriever that returns the top-k matching chunks."""
    logger.info("Creating retriever with top_k=%d", k)
    return vector_store.as_retriever(search_kwargs={"k": k})
