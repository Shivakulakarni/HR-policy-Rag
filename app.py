"""Streamlit chat app for the HR Policy Assistant.

Run with:  streamlit run app.py
"""

import hashlib
import html
import os
import warnings

warnings.filterwarnings("ignore", message=".*deprecated.*")
warnings.filterwarnings("ignore", category=DeprecationWarning)

import streamlit as st

from hr_assistant import chat_store, config
from hr_assistant.logger import get_logger
from hr_assistant.pipeline import ask_with_sources, build_hr_assistant, sync_now

logger = get_logger(__name__)

SAMPLE_QUESTIONS = [
    "How many paid annual leave days do I get?",
    "What is the work-from-home policy?",
    "What is the notice period during probation?",
    "Within how many days must reimbursement claims be submitted?",
]

CUSTOM_CSS = """
<style>
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

.main .block-container {
    max-width: 780px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding-bottom: 0.9rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid #E2E8F0;
    flex-wrap: wrap;
}

.topbar-title {
    margin: 0;
    font-size: 1.15rem;
    font-weight: 650;
    color: #0F172A;
    letter-spacing: -0.01em;
}

.topbar-meta {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.74rem;
    font-weight: 600;
    color: #0F4C81;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.22rem 0.65rem;
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #16A34A;
    display: inline-block;
}

.empty-hero {
    text-align: center;
    padding: 2.25rem 1rem 1.5rem 1rem;
}

.empty-hero h2 {
    margin: 0 0 0.45rem 0;
    font-size: 1.6rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
}

.empty-hero p {
    margin: 0 auto;
    max-width: 540px;
    font-size: 0.94rem;
    color: #64748B;
    line-height: 1.55;
}

[data-testid="stChatMessage"] {
    padding: 0.85rem 1rem;
    margin-bottom: 0.65rem;
    border-radius: 12px;
    line-height: 1.65;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #FFFFFF;
    border: 1px solid #F1F5F9;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] .stButton > button {
    text-align: left;
    justify-content: flex-start;
    border-radius: 8px;
    font-size: 0.85rem;
}

.sidebar-brand {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}

.sidebar-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin: 0.1rem 0 0.9rem 0;
}

.sidebar-label {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin: 1rem 0 0.45rem 0;
}

.citation-item {
    font-size: 0.82rem;
    color: #334155;
    padding: 0.35rem 0;
    border-bottom: 1px solid #F1F5F9;
}

.citation-item:last-child {
    border-bottom: none;
}
</style>
"""

st.set_page_config(
    page_title="Acme Corp · HR Policy Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Syncing HR knowledge base...")
def get_agent():
    return build_hr_assistant()


def _ensure_active_thread() -> str:
    """Return the active thread ID, reusing an empty 'New chat' thread if present."""
    threads = chat_store.list_threads()
    active_id = st.session_state.get("active_thread_id")
    if active_id and any(t["id"] == active_id for t in threads):
        return active_id

    for thread in threads:
        if thread["title"] == chat_store.DEFAULT_THREAD_TITLE and not chat_store.get_messages(thread["id"]):
            st.session_state.active_thread_id = thread["id"]
            return thread["id"]

    new_id = chat_store.create_thread()
    st.session_state.active_thread_id = new_id
    return new_id


def _start_new_thread() -> None:
    """Switch to an existing empty thread or create a new one."""
    for thread in chat_store.list_threads():
        if thread["title"] == chat_store.DEFAULT_THREAD_TITLE and not chat_store.get_messages(thread["id"]):
            st.session_state.active_thread_id = thread["id"]
            return
    st.session_state.active_thread_id = chat_store.create_thread()


def _save_uploaded_files(uploaded_files) -> bool:
    """Save newly uploaded HR files into data/uploads/ and return True if any changed."""
    if not uploaded_files:
        return False

    seen: set[str] = st.session_state.setdefault("kb_seen_hashes", set())
    os.makedirs(config.UPLOAD_DIR, exist_ok=True)
    changed = False

    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        key = f"{uploaded.name}:{digest}"
        if key in seen:
            continue

        safe_name = os.path.basename(uploaded.name)
        dest_path = os.path.join(config.UPLOAD_DIR, safe_name)
        with open(dest_path, "wb") as f:
            f.write(raw_bytes)
        seen.add(key)
        changed = True

    return changed


def _format_sync_message(summary: dict[str, list[str]]) -> str:
    return (
        f"Synced KB: {len(summary['added'])} added, "
        f"{len(summary['updated'])} updated, "
        f"{len(summary['deleted'])} removed, "
        f"{len(summary['unchanged'])} unchanged."
    )


def _render_citations(citations: list[dict] | None) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", icon=":material/description:"):
        for cite in citations:
            file_name = html.escape(str(cite.get("file_name", "Document")))
            page = cite.get("page")
            page_label = f" · Page {page}" if page else ""
            snippet = html.escape(str(cite.get("snippet", "")))
            st.markdown(
                f'<div class="citation-item"><strong>{file_name}{page_label}</strong><br/>{snippet}</div>',
                unsafe_allow_html=True,
            )


def submit_question(agent, thread_id: str, question: str) -> None:
    """Run guarded multi-turn RAG for the active thread and persist both turns + citations."""
    logger.info("=== Streamlit run: new question received (thread=%s) ===", thread_id)
    prior_messages = chat_store.get_messages(thread_id)
    chat_store.append_message(thread_id, "user", question)

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/corporate_fare:"):
        with st.spinner("Searching HR documents..."):
            answer, citations = ask_with_sources(agent, question, history=prior_messages)
        st.markdown(answer)
        _render_citations(citations)

    chat_store.append_message(thread_id, "assistant", answer, citations=citations)


try:
    agent = get_agent()
except ValueError as exc:
    st.error(
        f"Configuration error: {exc}\n\n"
        "On Streamlit Community Cloud, open **Manage app → Settings → Secrets** and add "
        "`GROQ_API_KEY`, `JINA_API_KEY`, and `QDRANT_PATH = \"qdrant_storage\"` (or `QDRANT_URL` + `QDRANT_API_KEY`)."
    )
    st.stop()
active_thread_id = _ensure_active_thread()

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

threads = chat_store.list_threads()
active_thread = next((t for t in threads if t["id"] == active_thread_id), None)
active_title = active_thread["title"] if active_thread else chat_store.DEFAULT_THREAD_TITLE
indexed_docs = chat_store.list_knowledge_docs()

with st.sidebar:
    st.markdown('<div class="sidebar-brand">Acme Corp HR</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Real-Time Policy Knowledge Base</div>', unsafe_allow_html=True)

    if st.button("New chat", key="new_chat", icon=":material/add:", type="primary", use_container_width=True):
        _start_new_thread()
        st.session_state.pending_question = None
        st.rerun()

    st.markdown('<div class="sidebar-label">Your chats</div>', unsafe_allow_html=True)
    for thread in threads:
        is_active = thread["id"] == active_thread_id
        col_title, col_del = st.columns([0.82, 0.18], gap="small")
        with col_title:
            label = f"● {thread['title']}" if is_active else thread["title"]
            if st.button(
                label,
                key=f"thread_{thread['id']}",
                type="secondary" if is_active else "tertiary",
                use_container_width=True,
            ):
                st.session_state.active_thread_id = thread["id"]
                st.session_state.pending_question = None
                st.rerun()
        with col_del:
            if st.button(
                "",
                key=f"del_{thread['id']}",
                icon=":material/delete:",
                type="tertiary",
                help="Delete chat",
                use_container_width=True,
            ):
                chat_store.delete_thread(thread["id"])
                if is_active:
                    st.session_state.pop("active_thread_id", None)
                st.rerun()

    st.divider()
    st.markdown('<div class="sidebar-label">Knowledge Base</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload HR docs (.pdf, .docx, .txt, .md)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key="kb_uploader",
    )
    if _save_uploaded_files(uploaded_files):
        with st.spinner("Indexing uploaded documents..."):
            summary = sync_now()
        st.session_state["kb_sync_status"] = _format_sync_message(summary)
        st.rerun()

    if st.button("Re-sync data folder", key="resync_kb", icon=":material/sync:", use_container_width=True):
        with st.spinner("Syncing data folder..."):
            summary = sync_now()
        st.session_state["kb_sync_status"] = _format_sync_message(summary)
        st.rerun()

    if st.session_state.get("kb_sync_status"):
        st.caption(st.session_state["kb_sync_status"])

    with st.expander(f"Indexed documents ({len(indexed_docs)})", icon=":material/folder_open:"):
        if not indexed_docs:
            st.caption("No documents indexed yet.")
        for doc in indexed_docs:
            source = doc["source"]
            is_upload = source.startswith("uploads/")
            col_doc, col_rm = st.columns([0.82, 0.18], gap="small")
            with col_doc:
                st.caption(f"**{doc['file_name']}** · {doc['chunk_count']} chunks")
            with col_rm:
                if is_upload and st.button(
                    "",
                    key=f"rm_doc_{source}",
                    icon=":material/close:",
                    type="tertiary",
                    help="Remove uploaded document",
                    use_container_width=True,
                ):
                    target_path = os.path.join(config.DATA_DIR, source.replace("/", os.sep))
                    if os.path.isfile(target_path):
                        os.remove(target_path)
                    summary = sync_now()
                    st.session_state["kb_sync_status"] = _format_sync_message(summary)
                    st.rerun()

    st.caption("Incremental Qdrant sync · Thread memory & guardrails active.")

st.markdown(
    f"""
    <div class="topbar">
        <h1 class="topbar-title">{html.escape(active_title)}</h1>
        <span class="topbar-meta"><span class="status-dot"></span>{len(indexed_docs)} Doc(s) Indexed · Guardrails Active</span>
    </div>
    """,
    unsafe_allow_html=True,
)

messages = chat_store.get_messages(active_thread_id)

if not messages and not st.session_state.pending_question:
    st.markdown(
        """
        <div class="empty-hero">
            <h2>How can I help with HR policy?</h2>
            <p>Ask questions across all indexed HR documents or upload new policy files in the sidebar. Each thread remembers your conversation and cites sources.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            if st.button(sample, key=f"welcome_q_{idx}", use_container_width=True):
                st.session_state.pending_question = sample
                st.rerun()

for message in messages:
    avatar = ":material/person:" if message["role"] == "user" else ":material/corporate_fare:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_citations(message.get("citations"))

typed_question = st.chat_input("Message HR Policy Assistant...")
queued_question = st.session_state.pending_question
if queued_question:
    st.session_state.pending_question = None

active_question = typed_question or queued_question
if active_question:
    is_first_turn = len(messages) == 0
    submit_question(agent, active_thread_id, active_question)
    if is_first_turn:
        st.rerun()
