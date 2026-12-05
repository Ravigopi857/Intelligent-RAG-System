"""
Admin-only view: user management, audit logs, system status.
"""

import streamlit as st

from src.auth.service import (
    get_audit_logs,
    list_all_users,
    toggle_user_active,
    update_user_role,
)
from src.ui.styles import role_badge

VALID_ROLES = ["Admin", "User", "Viewer"]


def render_admin_view(user: dict) -> None:
    """Render admin panel. Guards against non-admin access server-side."""
    if user.get("role") != "Admin":
        st.error("Access denied. Administrator privileges required.")
        return

    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Administration</h1>
            <div class="page-subtitle">Manage user roles, review audit logs, and monitor system health.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tab_users, tab_audit, tab_status = st.tabs(["User Management", "Audit Logs", "System Status"])

    with tab_users:
        _render_user_management(user)

    with tab_audit:
        _render_audit_logs()

    with tab_status:
        _render_system_status()


def _render_user_management(admin: dict) -> None:
    st.markdown("### User Management")
    try:
        users = list_all_users()
    except ConnectionError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to load user directory.")
        return

    if not users:
        st.info("No users found.")
        return

    for u in users:
        uid = u["user_id"]
        is_self = uid == admin["user_id"]

        with st.container():
            col1, col2, col3, col4 = st.columns([3, 2, 1.5, 1.5])
            with col1:
                st.markdown(
                    f"**{u['username']}**  {role_badge(u['role'])}",
                    unsafe_allow_html=True,
                )
                st.caption(u.get("email", ""))
            with col2:
                if not is_self:
                    new_role = st.selectbox(
                        "Role",
                        VALID_ROLES,
                        index=VALID_ROLES.index(u["role"]),
                        key=f"role_{uid}",
                        label_visibility="collapsed",
                    )
                    if new_role != u["role"]:
                        if st.button("Apply", key=f"apply_{uid}"):
                            try:
                                update_user_role(admin["user_id"], uid, new_role)
                                st.success(f"Role updated to {new_role}.")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))
                else:
                    st.caption("Current session")
            with col3:
                is_active = u.get("is_active", True)
                st.caption("Active" if is_active else "Disabled")
            with col4:
                if not is_self:
                    action_label = "Disable" if is_active else "Enable"
                    if st.button(action_label, key=f"toggle_{uid}"):
                        try:
                            toggle_user_active(admin["user_id"], uid, not is_active)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

            st.markdown("---")


def _render_audit_logs() -> None:
    st.markdown("### Audit Logs")
    limit = st.slider("Show latest entries", 10, 200, 50)
    try:
        logs = get_audit_logs(limit=limit)
    except ConnectionError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Unable to load audit logs.")
        return

    if not logs:
        st.info("No audit events recorded yet.")
        return

    import pandas as pd
    rows = []
    for log in logs:
        rows.append({
            "Timestamp (UTC)": str(log.get("created_at", ""))[:19],
            "User ID": log.get("user_id", "")[:10],
            "Role": log.get("role", ""),
            "Action": log.get("action", ""),
            "Target": str(log.get("target", ""))[:40],
            "Status": log.get("status", ""),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)


def _render_system_status() -> None:
    st.markdown("### System Status")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Vector Index**")
        try:
            from src.vector_store import get_qdrant_client, get_collection_info
            from src.config import QDRANT_COLLECTION
            client = get_qdrant_client()
            info = get_collection_info(client, QDRANT_COLLECTION)
            st.metric("Indexed Chunks", info.get("count", 0))
            st.caption(f"Index Status: {info.get('status', 'unknown')} · Dimensions: {info.get('vector_size', 0)}")
        except Exception:
            st.error("Vector index is currently unreachable.")

    with col2:
        st.markdown("**Data Store**")
        try:
            from src.auth.database import _get_db
            db = _get_db()
            for col_name in sorted(db.list_collection_names()):
                st.metric(col_name, db[col_name].count_documents({}))
        except Exception:
            st.error("Database is currently unreachable.")
