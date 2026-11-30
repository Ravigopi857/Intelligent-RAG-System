"""
MongoDB connection, collection helpers, indexes, resilient retries, and bootstrap seeding.
"""

import json
import logging
import os
from pathlib import Path
import time
from typing import Callable, Optional, TypeVar

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import (
    AutoReconnect,
    ConnectionFailure,
    DuplicateKeyError,
    NetworkTimeout,
    ServerSelectionTimeoutError,
)

load_dotenv()
logger = logging.getLogger(__name__)

T = TypeVar("T")

_CLIENT: Optional[MongoClient] = None
_DB: Optional[Database] = None

SHARED_DOC_IDS = [
    "rag-architect-pdf",
    "company-hr-policy",
    "engineering-standards",
    "onboarding-guide",
    "product-knowledge-base",
    "security-policy",
]


def reset_client() -> None:
    """Close and reset the singleton MongoClient so the next call reconnects cleanly."""
    global _CLIENT, _DB
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:
            pass
    _CLIENT = None
    _DB = None


def _get_db() -> Database:
    """Singleton PyMongo database connection with Atlas-resilient pool & timeouts."""
    global _CLIENT, _DB
    if _DB is None:
        url = os.environ.get("MONGODB_URL", "")
        db_name = os.environ.get("MONGODB_DB_NAME", "advanced_rag")
        if not url:
            raise RuntimeError("MONGODB_URL environment variable is not set.")
        _CLIENT = MongoClient(
            url,
            serverSelectionTimeoutMS=10000,
            connectTimeoutMS=10000,
            socketTimeoutMS=20000,
            maxIdleTimeMS=45000,
            maxPoolSize=20,
            heartbeatFrequencyMS=10000,
            retryWrites=True,
            retryReads=True,
        )
        _DB = _CLIENT[db_name]
        logger.info("Initialized MongoDB client for database: %s", db_name)
    return _DB


def run_with_mongo_retry(operation: Callable[[], T], max_retries: int = 2) -> T:
    """
    Execute a MongoDB operation with bounded retries on transient network/socket errors.
    Resets the client on connection drops and raises a sanitized ConnectionError if persistent.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return operation()
        except (DuplicateKeyError, ValueError, PermissionError):
            raise
        except (
            AutoReconnect,
            ConnectionFailure,
            NetworkTimeout,
            ServerSelectionTimeoutError,
        ) as exc:
            last_exc = exc
            logger.warning(
                "Transient MongoDB connection issue (attempt %d/%d). Reconnecting...",
                attempt + 1,
                max_retries + 1,
            )
            reset_client()
            if attempt < max_retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            break

    logger.error("MongoDB operation failed after %d attempts.", max_retries + 1)
    raise ConnectionError(
        "Database service is temporarily unavailable. Please try again in a moment."
    ) from last_exc


def get_users_col() -> Collection:
    return _get_db()["users"]


def get_chat_history_col() -> Collection:
    return _get_db()["chat_history"]


def get_audit_logs_col() -> Collection:
    return _get_db()["audit_logs"]


def get_document_metadata_col() -> Collection:
    return _get_db()["document_metadata"]


def create_indexes() -> None:
    """Create unique and query indexes. Safe to call multiple times."""
    def _op():
        users = get_users_col()
        users.create_index([("email", ASCENDING)], unique=True, name="idx_email")
        users.create_index([("username", ASCENDING)], unique=True, name="idx_username")

        chat_col = get_chat_history_col()
        chat_col.create_index([("user_id", ASCENDING)], name="idx_chat_user")
        chat_col.create_index([("created_at", ASCENDING)], name="idx_chat_time")

        audit_col = get_audit_logs_col()
        audit_col.create_index([("user_id", ASCENDING)], name="idx_audit_user")
        audit_col.create_index([("created_at", ASCENDING)], name="idx_audit_time")

        doc_col = get_document_metadata_col()
        doc_col.create_index([("doc_id", ASCENDING)], unique=True, name="idx_doc_id")
        doc_col.create_index([("owner_id", ASCENDING)], name="idx_doc_owner")

    try:
        run_with_mongo_retry(_op, max_retries=1)
        logger.info("MongoDB indexes verified/created.")
    except Exception as exc:
        logger.warning("Index creation warning: %s", exc)


def seed_shared_documents() -> None:
    """
    Upsert the 6 shared documents into document_metadata.
    Reads chunk counts from ingestion_manifest.json if available.
    Safe to call multiple times (idempotent).
    """
    try:
        manifest_path = Path("data/processed/ingestion_manifest.json")
        chunks_per_doc = {}
        if manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunks_per_doc = data.get("chunks_per_doc", {})

        def _op():
            col = get_document_metadata_col()
            for doc_id in SHARED_DOC_IDS:
                col.update_one(
                    {"doc_id": doc_id},
                    {
                        "$setOnInsert": {
                            "doc_id": doc_id,
                            "owner_id": "system",
                            "visibility": "shared",
                            "display_name": doc_id.replace("-", " ").title(),
                            "chunk_count": chunks_per_doc.get(doc_id, 0),
                            "source": "ingestion_manifest",
                        }
                    },
                    upsert=True,
                )

        run_with_mongo_retry(_op, max_retries=1)
        logger.info("Shared documents seeded in document_metadata.")
    except Exception as exc:
        logger.warning("seed_shared_documents error: %s", exc)


def bootstrap_admin() -> None:
    """
    Create the initial Admin user from env vars ONLY when no Admin exists.
    Completely idempotent — safe to call on every startup.
    """
    from src.auth.security import hash_password

    username = os.environ.get("BOOTSTRAP_ADMIN_USERNAME", "")
    email = os.environ.get("BOOTSTRAP_ADMIN_EMAIL", "")
    password = os.environ.get("BOOTSTRAP_ADMIN_PASSWORD", "")

    if not (username and email and password):
        return

    from datetime import datetime, timezone

    def _op():
        users_col = get_users_col()
        if users_col.count_documents({"role": "Admin"}) > 0:
            return
        hashed = hash_password(password)
        users_col.insert_one(
            {
                "username": username,
                "email": email,
                "password_hash": hashed,
                "role": "Admin",
                "created_at": datetime.now(timezone.utc),
                "last_login": None,
                "is_active": True,
            }
        )
        logger.info("Bootstrap Admin created: %s", username)

    run_with_mongo_retry(_op, max_retries=1)


def initialize_db() -> None:
    """Run all startup DB tasks: indexes, seed docs, bootstrap admin."""
    try:
        create_indexes()
        seed_shared_documents()
        bootstrap_admin()
    except Exception as exc:
        logger.error("DB initialization error: %s", exc)
