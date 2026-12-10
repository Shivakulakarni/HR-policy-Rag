"""Step 5: wrap the retriever as a tool the agent can call and capture citations."""

from contextvars import ContextVar
from typing import Any

from langchain.tools import tool

from hr_assistant.logger import get_logger

logger = get_logger(__name__)

_citations_var: ContextVar[list[dict[str, Any]] | None] = ContextVar("hr_citations", default=None)


def start_citation_capture():
    """Start capturing retrieved chunk citations for the current ask() call."""
    buf: list[dict[str, Any]] = []
    token = _citations_var.set(buf)
    return buf, token


def stop_citation_capture(token) -> None:
    """Reset the citation capture context variable."""
    _citations_var.reset(token)


def _format_chunk(chunk) -> str:
    meta = chunk.metadata or {}
    file_name = meta.get("file_name") or meta.get("source") or "hr_policy"
    page = meta.get("page")
    header = f"[Source: {file_name} | Page: {page}]" if page else f"[Source: {file_name}]"
    return f"{header}\n{chunk.page_content}"


def create_search_tool(retriever):
    """Return a @tool function that searches the indexed HR policy documents."""

    @tool
    def search_hr_policy(question: str) -> str:
        """Search the company HR policy documents for information about leave, work from home,
        probation, notice period, reimbursement, code of conduct, holidays, benefits, or exit process."""
        logger.info("search_hr_policy called with query: %s", question)
        matching_chunks = retriever.invoke(question)
        logger.info("Found %d matching chunk(s)", len(matching_chunks))

        capture_buf = _citations_var.get()
        if capture_buf is not None:
            for chunk in matching_chunks:
                meta = chunk.metadata or {}
                snippet = " ".join(chunk.page_content.split())
                if len(snippet) > 220:
                    snippet = snippet[:217].rstrip() + "..."
                capture_buf.append(
                    {
                        "source": meta.get("source", "hr_policy.txt"),
                        "file_name": meta.get("file_name") or meta.get("source") or "hr_policy.txt",
                        "page": meta.get("page"),
                        "snippet": snippet,
                    }
                )

        return "\n\n".join(_format_chunk(chunk) for chunk in matching_chunks)

    return search_hr_policy
