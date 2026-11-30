"""
Auth service: signup, login, logout, role management, chat history, audit logging,
and document permission resolution with resilient MongoDB retries.
"""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional, Tuple

from pymongo.errors import DuplicateKeyError

from src.auth.database import (
    SHARED_DOC_IDS,
    get_audit_logs_col,
    get_chat_history_col,
    get_document_metadata_col,
    get_users_col,
    run_with_mongo_retry,
)
from src.auth.security import create_token, hash_password, verify_password

logger = logging.getLogger(__name__)

VALID_ROLES = {"Admin", "User", "Viewer"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _serialize_user(doc: dict) -> dict:
    """Strip internal _id and password_hash before returning to callers."""
    return {
        "user_id": str(doc.get("_id", "")),
        "username": doc.get("username", ""),
        "email": doc.get("email", ""),
        "role": doc.get("role", "User"),
        "created_at": doc.get("created_at"),
        "last_login": doc.get("last_login"),
        "is_active": doc.get("is_active", True),
    }


# ---------------------------------------------------------------------------
# Signup / Login / Logout
# ---------------------------------------------------------------------------

def signup_user(username: str, email: str, password: str) -> dict:
    """
    Register a new user. Role is always 'User' (cannot be chosen by public).
    Raises ValueError on duplicate email/username or invalid input.
    """
    if not username or not email or not password:
        raise ValueError("Username, email, and password are required.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")

    hashed = hash_password(password)

    def _op():
        users_col = get_users_col()
        try:
            result = users_col.insert_one(
                {
                    "username": username.strip(),
                    "email": email.strip().lower(),
                    "password_hash": hashed,
                    "role": "User",
                    "created_at": _now(),
                    "last_login": None,
                    "is_active": True,
                }
            )
        except DuplicateKeyError as exc:
            msg = str(exc)
            if "email" in msg:
                raise ValueError("Email is already registered.") from exc
            raise ValueError("Username is already taken.") from exc
        return users_col.find_one({"_id": result.inserted_id}), result.inserted_id

    doc, inserted_id = run_with_mongo_retry(_op)
    log_audit(str(inserted_id), "User", "SIGNUP", email.strip().lower(), "SUCCESS")
    return _serialize_user(doc)


def login_user(email: str, password: str) -> Tuple[dict, str]:
    """
    Verify credentials and return (user_dict, jwt_token).
    Raises ValueError on invalid credentials/inactive account, ConnectionError on DB outage.
    """
    clean_email = email.strip().lower()

    def _op():
        users_col = get_users_col()
        doc = users_col.find_one({"email": clean_email})
        if not doc:
            raise ValueError("Invalid email or password.")
        if not doc.get("is_active", True):
            raise ValueError("Account is disabled. Contact an administrator.")
        if not verify_password(password, doc.get("password_hash", "")):
            raise ValueError("Invalid email or password.")
        users_col.update_one({"_id": doc["_id"]}, {"$set": {"last_login": _now()}})
        return doc

    doc = run_with_mongo_retry(_op)
    user = _serialize_user(doc)
    token = create_token(user["user_id"], user["username"], user["role"])
    log_audit(user["user_id"], user["role"], "LOGIN", clean_email, "SUCCESS")
    return user, token


def logout_user(user_id: str) -> None:
    """Log audit event for logout."""
    log_audit(user_id, "unknown", "LOGOUT", "", "SUCCESS")


# ---------------------------------------------------------------------------
# User Management (Admin-only operations)
# ---------------------------------------------------------------------------

def get_user_by_id(user_id: str) -> Optional[dict]:
    """Return serialized user dict or None."""
    from bson import ObjectId
    try:
        oid = ObjectId(user_id)
    except Exception:
        return None

    def _op():
        return get_users_col().find_one({"_id": oid})

    doc = run_with_mongo_retry(_op)
    return _serialize_user(doc) if doc else None


def update_user_role(admin_id: str, target_user_id: str, new_role: str) -> None:
    """Change target user's role. Only Admin can call this."""
    from bson import ObjectId

    if new_role not in VALID_ROLES:
        raise ValueError(f"Invalid role '{new_role}'. Must be one of {VALID_ROLES}.")

    admin = get_user_by_id(admin_id)
    if not admin or admin["role"] != "Admin":
        raise PermissionError("Only Admins can change user roles.")

    def _op():
        result = get_users_col().update_one(
            {"_id": ObjectId(target_user_id)},
            {"$set": {"role": new_role}},
        )
        if result.matched_count == 0:
            raise ValueError("Target user not found.")

    run_with_mongo_retry(_op)
    log_audit(admin_id, "Admin", "ROLE_CHANGE", target_user_id, "SUCCESS", details={"new_role": new_role})


def list_all_users() -> List[dict]:
    """Return all users."""
    def _op():
        return [_serialize_user(doc) for doc in get_users_col().find({})]

    return run_with_mongo_retry(_op)


def toggle_user_active(admin_id: str, target_user_id: str, active: bool) -> None:
    """Enable or disable a user account. Admin only."""
    from bson import ObjectId

    admin = get_user_by_id(admin_id)
    if not admin or admin["role"] != "Admin":
        raise PermissionError("Only Admins can enable/disable accounts.")

    def _op():
        get_users_col().update_one(
            {"_id": ObjectId(target_user_id)},
            {"$set": {"is_active": active}},
        )

    run_with_mongo_retry(_op)
    action = "ACTIVATE" if active else "DEACTIVATE"
    log_audit(admin_id, "Admin", action, target_user_id, "SUCCESS")


# ---------------------------------------------------------------------------
# Chat History
# ---------------------------------------------------------------------------

def save_chat(
    user_id: str,
    session_id: str,
    config: str,
    question: str,
    answer: str,
    chunk_ids: List[str],
    latency: float,
    tokens: int = 0,
) -> None:
    """Persist a chat turn to MongoDB."""
    def _op():
        get_chat_history_col().insert_one(
            {
                "user_id": user_id,
                "session_id": session_id,
                "config": config,
                "question": question,
                "answer": answer,
                "chunk_ids": chunk_ids,
                "latency_seconds": latency,
                "tokens": tokens,
                "created_at": _now(),
            }
        )

    run_with_mongo_retry(_op, max_retries=1)


def get_user_chat_history(user_id: str, limit: int = 50) -> List[dict]:
    """Return most recent chat entries for a user (newest first)."""
    def _op():
        cursor = get_chat_history_col().find(
            {"user_id": user_id},
            sort=[("created_at", -1)],
            limit=limit,
        )
        history = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            history.append(doc)
        return history

    return run_with_mongo_retry(_op)


# ---------------------------------------------------------------------------
# Audit Logging
# ---------------------------------------------------------------------------

def log_audit(
    user_id: str,
    role: str,
    action: str,
    target: str,
    status: str,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Write an audit log entry. Swallows exceptions to avoid disrupting user flow."""
    try:
        def _op():
            get_audit_logs_col().insert_one(
                {
                    "user_id": user_id,
                    "role": role,
                    "action": action,
                    "target": target,
                    "status": status,
                    "details": details or {},
                    "created_at": _now(),
                }
            )

        run_with_mongo_retry(_op, max_retries=1)
    except Exception as exc:
        logger.warning("audit_log write error: %s", exc)


def get_audit_logs(limit: int = 100) -> List[dict]:
    """Return most recent audit log entries."""
    def _op():
        cursor = get_audit_logs_col().find({}, sort=[("created_at", -1)], limit=limit)
        result = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            result.append(doc)
        return result

    return run_with_mongo_retry(_op)


# ---------------------------------------------------------------------------
# Document Permissions
# ---------------------------------------------------------------------------

def get_accessible_doc_ids(user_id: str, role: str) -> Optional[List[str]]:
    """
    Return list of doc_ids the user can access.
    - Admin -> None (unrestricted, no filter applied)
    - User -> all shared docs (from DB + SHARED_DOC_IDS) + own private docs
    - Viewer -> all shared docs (from DB + SHARED_DOC_IDS)
    """
    if role == "Admin":
        return None

    def _op():
        col = get_document_metadata_col()
        if role == "User":
            cursor = col.find(
                {"$or": [{"visibility": "shared"}, {"owner_id": user_id}]},
                {"doc_id": 1},
            )
        else:
            cursor = col.find({"visibility": "shared"}, {"doc_id": 1})
        return [d["doc_id"] for d in cursor if d.get("doc_id")]

    db_doc_ids = run_with_mongo_retry(_op)
    return sorted(set(SHARED_DOC_IDS) | set(db_doc_ids))


def register_document_metadata(
    doc_id: str,
    owner_id: str,
    display_name: str,
    chunk_count: int,
    visibility: str = "private",
) -> None:
    """Upsert document metadata entry for a newly ingested document."""
    def _op():
        get_document_metadata_col().update_one(
            {"doc_id": doc_id},
            {
                "$set": {
                    "owner_id": owner_id,
                    "display_name": display_name,
                    "chunk_count": chunk_count,
                    "visibility": visibility,
                    "updated_at": _now(),
                },
                "$setOnInsert": {"created_at": _now()},
            },
            upsert=True,
        )

    run_with_mongo_retry(_op)


def delete_document_metadata(doc_id: str, requester_id: str, role: str) -> None:
    """Delete document metadata. Admin can delete any; User can delete own private only."""
    def _op():
        doc_col = get_document_metadata_col()
        doc = doc_col.find_one({"doc_id": doc_id})
        if not doc:
            raise ValueError("Document not found.")

        if role != "Admin":
            if doc.get("owner_id") != requester_id:
                raise PermissionError("You can only delete your own documents.")
            if doc.get("visibility") == "shared":
                raise PermissionError("Cannot delete shared system documents.")

        doc_col.delete_one({"doc_id": doc_id})

    run_with_mongo_retry(_op)
    log_audit(requester_id, role, "DELETE_DOC", doc_id, "SUCCESS")


def get_all_document_metadata(role: str, user_id: str) -> List[dict]:
    """Return document metadata visible to the user."""
    if role == "Admin":
        query: Dict[str, Any] = {}
    elif role == "User":
        query = {"$or": [{"visibility": "shared"}, {"owner_id": user_id}]}
    else:
        query = {"visibility": "shared"}

    def _op():
        docs = []
        for doc in get_document_metadata_col().find(query, sort=[("visibility", -1), ("doc_id", 1)]):
            doc["_id"] = str(doc["_id"])
            docs.append(doc)
        return docs

    return run_with_mongo_retry(_op)
