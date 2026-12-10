"""All settings for the app live here, in one place."""

import os
from collections.abc import Mapping

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
DATA_FILE_PATH = os.path.join(DATA_DIR, "hr_policy.txt")
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx")

GUARD_MODEL_NAME = "openai/gpt-oss-safeguard-20b"
LLM_MODEL_NAME = "openai/gpt-oss-20b"
EMBEDDING_MODEL_NAME = "jina-embeddings-v2-base-en"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 60
TOP_K_RESULTS = 3

SYSTEM_PROMPT = (
    "You are a friendly, accurate HR assistant. Always use the search_hr_policy tool to look up "
    "facts before answering. When answering, reference the source document name returned by the tool. "
    "If the answer isn't in the search results, say you don't know instead of guessing."
)

GROQ_API_KEY: str | None = None
JINA_API_KEY: str | None = None
PORTKEY_API_KEY: str | None = None
LANGSMITH_TRACING: str = "false"
LANGSMITH_ENDPOINT: str | None = None
LANGSMITH_API_KEY: str | None = None
LANGSMITH_PROJECT: str | None = None
CHAT_DB_PATH: str = os.path.join(DATA_DIR, "chat_history.db")
QDRANT_URL: str | None = None
QDRANT_API_KEY: str | None = None
QDRANT_PATH: str | None = None
QDRANT_COLLECTION_NAME: str = "hr_policy"


def _clean_secret(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text or None


def _sync_streamlit_secrets_to_env() -> list[str]:
    """Populate os.environ from Streamlit st.secrets when available and return key names."""
    found_keys: list[str] = []
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, Mapping):
                for sub_key, sub_val in value.items():
                    cleaned = _clean_secret(sub_val)
                    if cleaned is not None:
                        k = str(sub_key).strip()
                        os.environ[k] = cleaned
                        found_keys.append(k)
            else:
                cleaned = _clean_secret(value)
                if cleaned is not None:
                    k = str(key).strip()
                    os.environ[k] = cleaned
                    found_keys.append(k)
    except Exception:
        pass
    return found_keys


def refresh_settings() -> list[str]:
    """Refresh runtime settings from .env, os.environ, and Streamlit st.secrets."""
    global GROQ_API_KEY, JINA_API_KEY, PORTKEY_API_KEY
    global LANGSMITH_TRACING, LANGSMITH_ENDPOINT, LANGSMITH_API_KEY, LANGSMITH_PROJECT
    global CHAT_DB_PATH, QDRANT_URL, QDRANT_API_KEY, QDRANT_PATH, QDRANT_COLLECTION_NAME

    load_dotenv()
    secret_keys = _sync_streamlit_secrets_to_env()

    GROQ_API_KEY = _clean_secret(os.getenv("GROQ_API_KEY"))
    JINA_API_KEY = _clean_secret(os.getenv("JINA_API_KEY"))
    PORTKEY_API_KEY = _clean_secret(os.getenv("PORTKEY_API_KEY"))

    LANGSMITH_TRACING = _clean_secret(os.getenv("LANGSMITH_TRACING")) or "false"
    LANGSMITH_ENDPOINT = _clean_secret(os.getenv("LANGSMITH_ENDPOINT"))
    LANGSMITH_API_KEY = _clean_secret(os.getenv("LANGSMITH_API_KEY"))
    LANGSMITH_PROJECT = _clean_secret(os.getenv("LANGSMITH_PROJECT"))

    CHAT_DB_PATH = _clean_secret(os.getenv("CHAT_DB_PATH")) or os.path.join(DATA_DIR, "chat_history.db")

    QDRANT_URL = _clean_secret(os.getenv("QDRANT_URL"))
    QDRANT_API_KEY = _clean_secret(os.getenv("QDRANT_API_KEY"))
    QDRANT_PATH = _clean_secret(os.getenv("QDRANT_PATH"))
    QDRANT_COLLECTION_NAME = _clean_secret(os.getenv("QDRANT_COLLECTION_NAME")) or "hr_policy"
    return secret_keys


refresh_settings()


def check_api_keys() -> None:
    """Stop early with a clear message if a required API key is missing."""
    secret_keys = refresh_settings()
    hint = f" (Detected st.secrets keys: {secret_keys})" if secret_keys else ""

    if not GROQ_API_KEY:
        raise ValueError(f"Missing GROQ_API_KEY. Please add it to .env or Streamlit Secrets.{hint}")
    if not JINA_API_KEY:
        raise ValueError(f"Missing JINA_API_KEY. Please add it to .env or Streamlit Secrets.{hint}")
    if not QDRANT_PATH:
        if not QDRANT_URL:
            raise ValueError(f"Missing QDRANT_URL (or QDRANT_PATH). Please add it to .env or Streamlit Secrets.{hint}")
        if QDRANT_URL.startswith("https://") and not QDRANT_API_KEY:
            raise ValueError(f"Missing QDRANT_API_KEY for Qdrant Cloud. Please add it to .env or Streamlit Secrets.{hint}")
