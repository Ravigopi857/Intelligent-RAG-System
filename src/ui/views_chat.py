"""
Knowledge Assistant chat view with live retrieval stage progress,
newest-first conversation ordering, and source-level citations.
"""

import html
import time
import uuid

import streamlit as st

from src.auth.service import get_accessible_doc_ids, save_chat
from src.config import BASELINE, DECOMPOSITION, EVERYTHING, HYBRID, RERANKER, SELF_QUERY
from src.pipeline import ask
from src.search import get_chunk
from src.ui.styles import role_badge


_CONFIG_MAP = {
    "Baseline (Vector)": BASELINE,
    "Hybrid Search": HYBRID,
    "Self-Query Filtering": SELF_QUERY,
    "Query Decomposition": DECOMPOSITION,
    "Hybrid + Reranker": RERANKER,
    "Full Pipeline (Everything)": EVERYTHING,
}

_VIEWER_CONFIGS = ["Baseline (Vector)", "Hybrid + Reranker"]


def render_chat_view(user: dict) -> None:
    """Render the Knowledge Assistant interface with newest conversations first."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">Knowledge Assistant</h1>
            <div class="page-subtitle">
                Signed in as <strong>{html.escape(user['username'])}</strong> &nbsp;{role_badge(user['role'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    role = user["role"]
    available_configs = _VIEWER_CONFIGS if role == "Viewer" else list(_CONFIG_MAP.keys())

    col1, col2 = st.columns([3, 1])
    with col1:
        default_idx = available_configs.index("Hybrid + Reranker") if "Hybrid + Reranker" in available_configs else 0
        config_name = st.selectbox(
            "Retrieval Strategy",
            available_configs,
            index=default_idx,
            help="Select how queries are expanded, retrieved, and ranked.",
        )
    with col2:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Session", type="secondary", use_container_width=True):
            st.session_state.pop("chat_turns", None)
            st.rerun()

    if "chat_turns" not in st.session_state:
        st.session_state.chat_turns = []

    # Top query input so new questions appear immediately at the top
    with st.form("ask_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a question",
            placeholder="Ask about company policies, engineering standards, product SLAs, or uploaded files...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Ask Question", type="primary")

    if submitted and question and question.strip():
        clean_q = question.strip()
        config = _CONFIG_MAP[config_name]

        # Immediately display submitted question
        st.markdown(f'<div class="question-card">{html.escape(clean_q)}</div>', unsafe_allow_html=True)

        try:
            accessible_doc_ids = get_accessible_doc_ids(user["user_id"], role)
        except ConnectionError as exc:
            st.error(str(exc))
            return

        with st.status("Searching your knowledge base...", expanded=True) as status:
            seen_stages = set()

            def _on_stage(stage_key: str, message: str) -> None:
                if stage_key not in seen_stages:
                    seen_stages.add(stage_key)
                    status.write(message)

            t_start = time.perf_counter()
            try:
                result = ask(
                    clean_q,
                    config,
                    accessible_doc_ids=accessible_doc_ids,
                    on_stage=_on_stage,
                )
            except Exception as exc:
                status.update(label="Search failed", state="error")
                st.error(f"Unable to process request: {exc}")
                return
            elapsed = time.perf_counter() - t_start
            status.update(label=f"Completed in {result.get('seconds', elapsed):.2f}s", state="complete", expanded=False)

        turn = {
            "question": clean_q,
            "answer": result.get("answer", ""),
            "ids": result.get("ids", []),
            "trace": result.get("trace", []),
            "config": config_name,
            "seconds": result.get("seconds", elapsed),
        }
        # Prepend newest conversation first
        st.session_state.chat_turns.insert(0, turn)

        try:
            session_id = st.session_state.get("session_id") or str(uuid.uuid4())
            st.session_state["session_id"] = session_id
            save_chat(
                user_id=user["user_id"],
                session_id=session_id,
                config=config_name,
                question=clean_q,
                answer=turn["answer"],
                chunk_ids=turn["ids"],
                latency=turn["seconds"],
            )
        except Exception:
            pass

        st.rerun()

    # Render newest turns first
    if not st.session_state.chat_turns:
        st.markdown(
            '<div class="empty-state">Enter a question above to search across your accessible company documents and uploaded files.</div>',
            unsafe_allow_html=True,
        )
        return

    for turn in st.session_state.chat_turns:
        _render_turn(turn)


def _render_turn(turn: dict) -> None:
    """Render a question/answer turn with latency metrics and numbered citations."""
    q_safe = html.escape(turn.get("question", ""))
    answer = turn.get("answer", "")
    ids = turn.get("ids", [])
    trace = turn.get("trace", [])
    config_name = turn.get("config", "")
    seconds = turn.get("seconds", 0.0)

    st.markdown(f'<div class="question-card">{q_safe}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="answer-card">{html.escape(answer)}</div>', unsafe_allow_html=True)

    rerank_step = next((t for t in trace if t.get("step") == "jina_rerank"), None)
    rerank_latency = rerank_step.get("seconds", 0.0) if rerank_step else 0.0
    retrieval_latency = sum(
        t.get("seconds", 0.0) for t in trace if t.get("step") != "generate"
    )
    rerank_html = (
        f"<div>Rerank: <span>{rerank_latency:.2f}s</span></div>" if rerank_step else ""
    )
    st.markdown(
        f"""<div class="latency-row">
            <div>Strategy: <span>{html.escape(config_name)}</span></div>
            <div>Total: <span>{seconds:.2f}s</span></div>
            <div>Retrieval: <span>{retrieval_latency:.2f}s</span></div>
            {rerank_html}
        </div>""",
        unsafe_allow_html=True,
    )

    if ids:
        with st.expander(f"Sources & Citations ({len(ids)} chunks)", expanded=False):
            for i, cid in enumerate(ids, 1):
                chunk = get_chunk(cid)
                if chunk:
                    meta = chunk.metadata or {}
                    source = html.escape(str(meta.get("source") or meta.get("doc_id") or "document"))
                    doc_id = html.escape(str(meta.get("doc_id", "")))
                    page = meta.get("page", 1)
                    rerank_badge = ' <span class="badge badge-rerank">Reranked</span>' if rerank_step else ""
                    score_text = ""
                    if rerank_step and "scores" in (rerank_step.get("metrics") or {}):
                        score = rerank_step["metrics"]["scores"].get(cid)
                        if score is not None:
                            score_text = f'<span class="cite-score">Relevance: {score:.3f}</span>'

                    preview = html.escape(chunk.page_content[:400])
                    if len(chunk.page_content) > 400:
                        preview += "..."

                    st.markdown(
                        f"""<div class="citation-box">
                            <div class="cite-header">[{i}] {source} ({doc_id}) · Page {page}{rerank_badge}{score_text}</div>
                            <div class="cite-body">{preview}</div>
                        </div>""",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="citation-box"><span class="cite-header">[{i}] {html.escape(cid)}</span></div>',
                        unsafe_allow_html=True,
                    )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
