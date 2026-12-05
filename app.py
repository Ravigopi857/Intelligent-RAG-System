"""
Enterprise Knowledge Intelligence Application.
Features:
- Collapsible left sidebar with human-written heading and role-based navigation
- Light/Dark theme switching, Print support, and Safe Clear Cache controls
- Role-Based Access Control (Admin, User, Viewer)
- JWT Session Authentication & bcrypt security
- Knowledge Assistant with live progress stages & newest-first conversations
- Knowledge Base Management with Document Permissions & Multi-doc Retrieval
- User-specific Chat History (newest first)
- Benchmark Leaderboard & Administration
"""

import html
import logging
from pathlib import Path
import time
from typing import Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.auth.database import initialize_db
from src.auth.security import decode_token
from src.auth.service import (
    get_user_by_id,
    get_user_chat_history,
    login_user,
    logout_user,
    signup_user,
)
from src.config import LADDER
from src.search import clear_search_caches, get_chunk, init_chunk_cache
from src.ui.styles import inject_styles, role_badge
from src.ui.views_admin import render_admin_view
from src.ui.views_chat import render_chat_view
from src.ui.views_docs import render_docs_view

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page Config & Startup Pre-warming
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Company Knowledge Portal",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"

inject_styles(st.session_state["theme"])


@st.cache_resource(show_spinner=False)
def _warm_resources() -> bool:
    """Pre-warm DB indexes and document chunk cache once per server process."""
    try:
        initialize_db()
    except Exception as exc:
        logger.error("DB init warning on startup: %s", exc)
    try:
        init_chunk_cache()
    except Exception as exc:
        logger.warning("Chunk cache warm warning: %s", exc)
    return True


_warm_resources()


# ---------------------------------------------------------------------------
# Auth State Helpers
# ---------------------------------------------------------------------------

def get_current_user() -> Optional[dict]:
    token = st.session_state.get("token")
    if not token:
        return None
    payload = decode_token(token)
    if not payload:
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        return None
    user = st.session_state.get("user")
    if not user:
        try:
            user = get_user_by_id(payload["sub"])
            st.session_state["user"] = user
        except ConnectionError:
            return None
    return user


# ---------------------------------------------------------------------------
# Top-Right Utility Controls (Theme, Print, Clear Cache)
# ---------------------------------------------------------------------------

def _render_top_toolbar() -> None:
    """Render a compact top-right three-dot menu (Appearance, Cache, Print)."""
    _, col_menu = st.columns([11, 1])

    with col_menu:
        is_dark = st.session_state["theme"] == "dark"
        with st.popover("⋮", help="Appearance, cache, and print options"):
            st.markdown('<div class="menu-section-title">Appearance</div>', unsafe_allow_html=True)
            light_label = "✓ Light Mode" if not is_dark else "Light Mode"
            dark_label = "✓ Dark Mode" if is_dark else "Dark Mode"

            if st.button(light_label, key="btn_theme_light", use_container_width=True):
                if is_dark:
                    st.session_state["theme"] = "light"
                    st.rerun()
            if st.button(dark_label, key="btn_theme_dark", use_container_width=True):
                if not is_dark:
                    st.session_state["theme"] = "dark"
                    st.rerun()

            st.markdown('<hr class="menu-divider">', unsafe_allow_html=True)
            st.markdown('<div class="menu-section-title">Cache</div>', unsafe_allow_html=True)
            if st.button("Clear Cache", key="btn_clear_cache", use_container_width=True):
                st.session_state["confirm_clear_cache"] = True

            st.markdown('<hr class="menu-divider">', unsafe_allow_html=True)
            st.markdown('<div class="menu-section-title">Print</div>', unsafe_allow_html=True)
            if st.button("Print Page", key="btn_print", use_container_width=True):
                st.session_state["trigger_print"] = True
                st.rerun()

    if st.session_state.pop("trigger_print", False):
        components.html("<script>window.parent.print();</script>", height=0)

    if st.session_state.get("confirm_clear_cache"):
        st.warning("Clear cached embeddings and reload local document index?")
        c1, c2, _ = st.columns([1.4, 1.1, 5.5])
        with c1:
            if st.button("Confirm Clear", key="btn_confirm_cache", use_container_width=True):
                st.cache_data.clear()
                clear_search_caches()
                st.session_state.pop("confirm_clear_cache", None)
                st.success("Search and application caches cleared.")
                st.rerun()
        with c2:
            if st.button("Cancel", key="btn_cancel_cache", use_container_width=True):
                st.session_state.pop("confirm_clear_cache", None)
                st.rerun()


# ---------------------------------------------------------------------------
# Authentication Page (Login / Signup)
# ---------------------------------------------------------------------------

def render_auth_page() -> None:
    _, col2, _ = st.columns([1.15, 1.7, 1.15])
    with col2:
        st.markdown(
            """
            <div class="auth-hero">
                <div class="auth-logo">KP</div>
                <h1 class="auth-title">Company Knowledge Portal</h1>
                <p class="auth-subtitle">
                    Sign in to search company handbooks, standards, and uploaded documents
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            with st.form("login_form"):
                login_email = st.text_input("Work Email", placeholder="name@company.com")
                login_pwd = st.text_input("Password", type="password")
                login_submit = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if login_submit:
                if not login_email or not login_pwd:
                    st.error("Please enter both email and password.")
                else:
                    try:
                        user, token = login_user(login_email, login_pwd)
                        st.session_state["token"] = token
                        st.session_state["user"] = user
                        st.success(f"Signed in as {user['username']}.")
                        time.sleep(0.2)
                        st.rerun()
                    except ValueError as err:
                        st.error(str(err))
                    except ConnectionError as err:
                        st.error(str(err))
                    except Exception:
                        st.error("Sign in failed due to a temporary service issue. Please try again.")

        with tab_signup:
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            st.caption("New accounts are created with standard User permissions.")
            with st.form("signup_form"):
                su_user = st.text_input("Username", placeholder="johndoe")
                su_email = st.text_input("Email", placeholder="john@company.com")
                su_pwd = st.text_input("Password (min 8 characters)", type="password")
                su_pwd2 = st.text_input("Confirm Password", type="password")
                su_submit = st.form_submit_button("Create Account", type="primary", use_container_width=True)

            if su_submit:
                if not su_user or not su_email or not su_pwd:
                    st.error("All fields are required.")
                elif su_pwd != su_pwd2:
                    st.error("Passwords do not match.")
                elif len(su_pwd) < 8:
                    st.error("Password must be at least 8 characters.")
                else:
                    try:
                        signup_user(su_user, su_email, su_pwd)
                        st.success("Account created successfully. You can now sign in.")
                    except ValueError as err:
                        st.error(str(err))
                    except ConnectionError as err:
                        st.error(str(err))
                    except Exception:
                        st.error("Account creation failed due to a temporary service issue. Please try again.")


# ---------------------------------------------------------------------------
# History View (Newest First)
# ---------------------------------------------------------------------------

def render_history_view(user: dict) -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Chat History</h1>
            <div class="page-subtitle">Your recent questions and grounded responses, ordered newest first.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        history = get_user_chat_history(user["user_id"], limit=50)
    except ConnectionError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to load chat history at the moment.")
        return

    if not history:
        st.markdown(
            '<div class="empty-state">No query history recorded yet. Ask a question in Knowledge Assistant to get started.</div>',
            unsafe_allow_html=True,
        )
        return

    for item in history:
        created = str(item.get("created_at", ""))[:19]
        config = item.get("config", "baseline")
        latency = item.get("latency_seconds", 0.0)
        q_preview = item.get("question", "")
        if len(q_preview) > 90:
            q_preview = q_preview[:90] + "..."

        with st.expander(f"{q_preview}  ({created})", expanded=False):
            st.markdown(f"**Strategy:** `{config}` · **Latency:** `{latency:.2f}s`")
            st.markdown(
                f'<div class="answer-card-standalone">{html.escape(item.get("answer", ""))}</div>',
                unsafe_allow_html=True,
            )

            chunk_ids = item.get("chunk_ids", [])
            if chunk_ids:
                st.markdown(f"**Cited Chunks ({len(chunk_ids)}):**")
                for i, cid in enumerate(chunk_ids, 1):
                    chunk = get_chunk(cid)
                    if chunk:
                        meta = chunk.metadata or {}
                        st.caption(f"[{i}] {meta.get('source', cid)} · Page {meta.get('page', 1)}")


# ---------------------------------------------------------------------------
# Benchmark Leaderboard View
# ---------------------------------------------------------------------------

def render_benchmark_view(user: dict) -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Benchmark Leaderboard</h1>
            <div class="page-subtitle">Evaluation metrics across all six retrieval configurations.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, _ = st.columns([2, 2, 4])
    with col1:
        run_smoke = st.button("Run Smoke Benchmark (2 Questions)")
    with col2:
        run_full = st.button("Run Full Benchmark (40 Questions)")

    if run_smoke or run_full:
        limit = 2 if run_smoke else None
        st.info(f"Running evaluation on {'2 smoke questions' if limit else 'all 40 dataset questions'}...")
        with st.spinner("Evaluation in progress..."):
            try:
                from run_ladder import run_benchmark
                run_benchmark(LADDER, limit=limit, resume=False)
                st.success("Benchmark completed.")
            except Exception as exc:
                st.error(f"Benchmark error: {exc}")

    results_file = Path("experiments/ladder_results.csv")
    if results_file.exists():
        df_bench = pd.read_csv(results_file)
        st.markdown("### Configuration Comparison")
        st.dataframe(df_bench, use_container_width=True, hide_index=True)

        chart_c1, chart_c2 = st.columns(2)
        with chart_c1:
            st.markdown("**Hit Rate & Completeness**")
            if "complete" in df_bench.columns and "hit_rate" in df_bench.columns:
                st.bar_chart(df_bench.set_index("config")[["hit_rate", "complete"]])
        with chart_c2:
            st.markdown("**MRR & NDCG**")
            if "mrr" in df_bench.columns and "ndcg" in df_bench.columns:
                st.bar_chart(df_bench.set_index("config")[["mrr", "ndcg"]])
    else:
        st.info("No benchmark results found yet. Run a smoke or full benchmark above to generate metrics.")


# ---------------------------------------------------------------------------
# Main App Router
# ---------------------------------------------------------------------------

def main() -> None:
    current_user = get_current_user()

    if not current_user:
        render_auth_page()
        return

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-mark">KP</div>
                <div>
                    <div class="brand-title">Company Knowledge Portal</div>
                    <div class="brand-subtitle">Internal Documents & Search</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        initial = html.escape((current_user.get("username") or "U")[0].upper())
        st.markdown(
            f"""
            <div class="user-card">
                <div class="user-avatar">{initial}</div>
                <div class="user-meta">
                    <div class="user-name">{html.escape(current_user['username'])}</div>
                    <div class="user-email">{html.escape(current_user.get('email', ''))}</div>
                    {role_badge(current_user['role'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        role = current_user["role"]
        nav_options = ["Knowledge Assistant", "Knowledge Base", "Chat History"]
        if role in ("Admin", "User"):
            nav_options.append("Benchmark Leaderboard")
        if role == "Admin":
            nav_options.append("Administration")

        st.markdown('<div class="sidebar-section-label">Workspace</div>', unsafe_allow_html=True)
        selected_nav = st.radio(
            "Navigation",
            nav_options,
            key="sidebar_nav",
            label_visibility="collapsed",
        )

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-section-label">Session</div>', unsafe_allow_html=True)
        if st.button("Sign Out", use_container_width=True):
            logout_user(current_user["user_id"])
            st.session_state.pop("token", None)
            st.session_state.pop("user", None)
            st.session_state.pop("chat_turns", None)
            st.rerun()

    _render_top_toolbar()

    if selected_nav == "Knowledge Assistant":
        render_chat_view(current_user)
    elif selected_nav == "Knowledge Base":
        render_docs_view(current_user)
    elif selected_nav == "Chat History":
        render_history_view(current_user)
    elif selected_nav == "Benchmark Leaderboard":
        render_benchmark_view(current_user)
    elif selected_nav == "Administration":
        render_admin_view(current_user)


if __name__ == "__main__":
    main()
