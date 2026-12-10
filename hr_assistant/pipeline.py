"""Wires all the components together into one ready-to-use agent.

This is the single entry point that main.py (CLI) and app.py (Streamlit)
both call. Each step is handled by its own small module.
"""

from typing import Any

from hr_assistant import config
from hr_assistant.agent import create_hr_agent
from hr_assistant.document_loader import load_document
from hr_assistant.guardrails import REFUSAL_MESSAGE, check_input, check_output
from hr_assistant.llm import get_llm
from hr_assistant.logger import get_logger
from hr_assistant.splitter import split_into_chunks
from hr_assistant.tools import create_search_tool, start_citation_capture, stop_citation_capture
from hr_assistant.tracing import check_langsmith_tracing
from hr_assistant.vector_store import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    sync_knowledge_base,
    vector_store_exists,
)

logger = get_logger(__name__)

MAX_HISTORY_MESSAGES = 6


def sync_now() -> dict[str, list[str]]:
    """Incrementally sync documents in data/ into Qdrant and the manifest."""
    return sync_knowledge_base(data_dir=config.DATA_DIR)


def build_vector_store_for_document(file_path: str | None = None):
    """Sync data/ into Qdrant incrementally, or build from an explicit single file path."""
    if file_path is None or file_path == config.DATA_FILE_PATH:
        summary = sync_now()
        print(
            "Knowledge base synced "
            f"(added={len(summary['added'])}, updated={len(summary['updated'])}, "
            f"deleted={len(summary['deleted'])}, unchanged={len(summary['unchanged'])})."
        )
        return load_vector_store()

    if vector_store_exists():
        print("Found an existing Qdrant collection, connecting to it (fast, no re-embedding).")
        logger.info("Qdrant collection already exists, reusing it")
        return load_vector_store()

    documents = load_document(file_path)
    chunks = split_into_chunks(documents)
    vector_store = build_vector_store(chunks)
    return vector_store


def build_hr_assistant(file_path: str | None = None):
    """Build the full RAG agent, ready to answer questions."""
    logger.info("Building HR assistant...")
    config.check_api_keys()
    check_langsmith_tracing()

    vector_store = build_vector_store_for_document(file_path)
    retriever = get_retriever(vector_store)
    search_tool = create_search_tool(retriever)

    llm = get_llm()
    agent = create_hr_agent(llm, [search_tool])

    logger.info("HR assistant is ready to take questions")
    return agent


def _build_agent_messages(question: str, history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Combine recent valid conversation turns with the current user question."""
    messages: list[dict[str, str]] = []
    if history:
        cleaned: list[dict[str, str]] = []
        for msg in history:
            role, content = msg.get("role"), msg.get("content")
            if role not in ("user", "assistant") or not content:
                continue
            if role == "assistant" and content == REFUSAL_MESSAGE:
                if cleaned and cleaned[-1]["role"] == "user":
                    cleaned.pop()
                continue
            cleaned.append({"role": role, "content": content})
        messages.extend(cleaned[-MAX_HISTORY_MESSAGES:])
    messages.append({"role": "user", "content": question})
    return messages


def _dedupe_citations(raw_citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, Any]] = set()
    unique: list[dict[str, Any]] = []
    for item in raw_citations:
        key = (str(item.get("source")), item.get("page"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def ask_with_sources(
    agent,
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Ask the agent a question and return (answer_text, deduplicated_citations)."""
    logger.info("User question: %s", question)

    input_is_safe, _ = check_input(question)
    if not input_is_safe:
        return REFUSAL_MESSAGE, []

    messages = _build_agent_messages(question, history)
    raw_citations, token = start_citation_capture()
    try:
        response = agent.invoke({"messages": messages})
    finally:
        stop_citation_capture(token)

    answer = response["messages"][-1].content
    logger.info("Final answer: %s", answer)

    output_is_safe, _ = check_output(answer)
    if not output_is_safe:
        return REFUSAL_MESSAGE, []

    return answer, _dedupe_citations(raw_citations)


def ask(agent, question: str, history: list[dict[str, Any]] | None = None) -> str:
    """Ask the agent a question (optionally with thread history) and return plain text."""
    answer, _ = ask_with_sources(agent, question, history=history)
    return answer
