"""All settings for the app live here, in one place."""


import os
from dotenv import load_dotenv

load_dotenv()


def _sync_streamlit_secrets_to_env() -> None:
    """Populate os.environ from Streamlit Cloud st.secrets when available."""
    try:
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, dict):
                for sub_key, sub_val in value.items():
                    if sub_val is not None:
                        os.environ.setdefault(str(sub_key), str(sub_val))
            elif value is not None:
                os.environ.setdefault(str(key), str(value))
    except Exception:
        pass


_sync_streamlit_secrets_to_env()

## ENV VAR / SECRET - LLMS 

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")

# GATEWAY 

PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")

# GUARD MODEL 

GUARD_MODEL_NAME = "openai/gpt-oss-safeguard-20b"

# TRACING 

LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT")





## DEFINE PATH - DATA / VECTOR STORE 

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
DATA_FILE_PATH = os.path.join(DATA_DIR, "hr_policy.txt")
CHAT_DB_PATH = os.getenv("CHAT_DB_PATH", os.path.join(DATA_DIR, "chat_history.db"))
SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".docx")

## VECTORE STORES 

# IN MEMORY 
# persistent memory - vectors # 100gb - ingestion 
# cloud memory 

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_PATH = os.getenv("QDRANT_PATH")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policy")

## MODELS 
# LLM and EMBEDING MODEL 

LLM_MODEL_NAME = "openai/gpt-oss-20b"

EMBEDDING_MODEL_NAME = "jina-embeddings-v2-base-en"

## CHUNK / TEXT SPLITTING CONFIG 

CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

# RETRIVAL RESULTS 
TOP_K_RESULTS = 3


## SYSTEM INSTRUCTIONS 

SYSTEM_PROMPT = (
    "You are a friendly, accurate HR assistant. Always use the search_hr_policy tool to look up "
    "facts before answering. When answering, reference the source document name returned by the tool. "
    "If the answer isn't in the search results, say you don't know instead of guessing."
)


def check_api_keys() -> None:
    """Stop early with a clear message if a required API key is missing."""
    if not GROQ_API_KEY:
        raise ValueError("Missing GROQ_API_KEY. Please add it to your .env file.")
    if not JINA_API_KEY:
        raise ValueError("Missing JINA_API_KEY. Please add it to your .env file.")
    if not QDRANT_PATH:
        if not QDRANT_URL:
            raise ValueError("Missing QDRANT_URL (or QDRANT_PATH). Please add it to your .env file.")
        if QDRANT_URL.startswith("https://") and not QDRANT_API_KEY:
            raise ValueError("Missing QDRANT_API_KEY for Qdrant Cloud. Please add it to your .env file.")
