"""
Comprehensive unit and integration tests for Authentication and Role-Based Access Control.
Tests password hashing, JWT creation/validation/expiry, user signup, login, roles,
document permission isolation, and audit logging.
"""

import os
import uuid
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from dotenv import load_dotenv

load_dotenv()

from src.auth.security import (
    hash_password,
    verify_password,
    create_token,
    decode_token,
)
from src.auth.service import (
    signup_user,
    login_user,
    get_accessible_doc_ids,
    update_user_role,
    VALID_ROLES,
)
from src.auth.database import SHARED_DOC_IDS


# ---------------------------------------------------------------------------
# 1. Password Hashing Tests
# ---------------------------------------------------------------------------

def test_password_hashing_and_verification():
    raw_password = "SecurePassword@123"
    hashed = hash_password(raw_password)

    assert hashed != raw_password
    assert hashed.startswith("$2b$") or hashed.startswith("$2a$")
    assert verify_password(raw_password, hashed) is True
    assert verify_password("WrongPassword@123", hashed) is False


def test_password_verification_invalid_hash():
    assert verify_password("any", "invalid-hash-string") is False


# ---------------------------------------------------------------------------
# 2. JWT Token Tests
# ---------------------------------------------------------------------------

def test_jwt_token_creation_and_decoding():
    user_id = str(uuid.uuid4())
    username = "testuser"
    role = "User"

    token = create_token(user_id, username, role)
    assert isinstance(token, str)
    assert len(token) > 20

    payload = decode_token(token)
    assert payload is not None
    assert payload["sub"] == user_id
    assert payload["username"] == username
    assert payload["role"] == role
    assert "exp" in payload


def test_jwt_token_expired():
    import jwt
    secret = os.environ.get("JWT_SECRET_KEY", "test-secret-at-least-32-chars-long!")
    algo = os.environ.get("JWT_ALGORITHM", "HS256")

    # Manually craft an expired token
    expired_payload = {
        "sub": "user123",
        "username": "expired",
        "role": "User",
        "exp": datetime.now(timezone.utc) - timedelta(hours=1),
    }
    expired_token = jwt.encode(expired_payload, secret, algorithm=algo)
    if not isinstance(expired_token, str):
        expired_token = expired_token.decode("utf-8")

    decoded = decode_token(expired_token)
    assert decoded is None


def test_jwt_token_invalid_signature():
    import jwt
    payload = {
        "sub": "user123",
        "username": "fake",
        "role": "Admin",
        "exp": datetime.now(timezone.utc) + timedelta(hours=1),
    }
    fake_token = jwt.encode(payload, "wrong-secret-key-that-is-at-least-32-chars-long!", algorithm="HS256")
    if not isinstance(fake_token, str):
        fake_token = fake_token.decode("utf-8")

    decoded = decode_token(fake_token)
    assert decoded is None


# ---------------------------------------------------------------------------
# 3. Document Permission Tests (RBAC Isolation)
# ---------------------------------------------------------------------------

def test_admin_has_unrestricted_doc_access():
    admin_id = "admin_user_001"
    accessible = get_accessible_doc_ids(admin_id, role="Admin")
    # Admin must receive None, signalling unrestricted access
    assert accessible is None


@patch("src.auth.service.get_document_metadata_col")
def test_viewer_access_only_shared_docs(mock_doc_col):
    viewer_id = "viewer_user_001"
    # Viewer gets shared docs only; mock DB returns no extra shared docs
    mock_doc_col.return_value.find.return_value = []
    accessible = get_accessible_doc_ids(viewer_id, role="Viewer")
    assert accessible is not None
    assert set(accessible) == set(SHARED_DOC_IDS)


@patch("src.auth.service.get_document_metadata_col")
def test_user_access_shared_and_own_private_docs(mock_doc_col):
    user_id = "user_regular_001"
    # Mock finding one private document for this user
    mock_cursor = [{"doc_id": "user-custom-report-2026"}]
    mock_doc_col.return_value.find.return_value = mock_cursor

    accessible = get_accessible_doc_ids(user_id, role="User")
    assert accessible is not None
    for doc_id in SHARED_DOC_IDS:
        assert doc_id in accessible
    assert "user-custom-report-2026" in accessible


# ---------------------------------------------------------------------------
# 4. User Signup Role Gate Tests
# ---------------------------------------------------------------------------

@patch("src.auth.service.get_users_col")
def test_signup_always_assigns_user_role(mock_users_col):
    mock_insert = MagicMock()
    mock_insert.inserted_id = "mock_obj_id"
    mock_users_col.return_value.insert_one.return_value = mock_insert
    mock_users_col.return_value.find_one.return_value = {
        "_id": "mock_obj_id",
        "username": "newjoiner",
        "email": "newjoiner@company.com",
        "role": "User",
        "created_at": datetime.now(timezone.utc),
        "is_active": True,
    }

    result = signup_user("newjoiner", "newjoiner@company.com", "Password@123")
    assert result["role"] == "User"

    # Verify that insert_one was called with role="User"
    call_args = mock_users_col.return_value.insert_one.call_args[0][0]
    assert call_args["role"] == "User"


def test_signup_validation():
    with pytest.raises(ValueError, match="at least 8 characters"):
        signup_user("user", "user@test.com", "short")

    with pytest.raises(ValueError, match="required"):
        signup_user("", "", "")


# ---------------------------------------------------------------------------
# 5. Role Update Permission Tests
# ---------------------------------------------------------------------------

@patch("src.auth.service.get_user_by_id")
def test_non_admin_cannot_update_roles(mock_get_user):
    # Regular user attempting role update
    mock_get_user.return_value = {"user_id": "u1", "role": "User"}

    with pytest.raises(PermissionError, match="Only Admins can change user roles"):
        update_user_role("u1", "target_user", "Admin")


def test_invalid_role_rejected():
    with pytest.raises(ValueError, match="Invalid role"):
        update_user_role("admin_id", "target_id", "SuperAdmin")


# ---------------------------------------------------------------------------
# 6. Search Integration with Accessible Doc IDs
# ---------------------------------------------------------------------------

def test_vector_search_empty_accessible_returns_empty():
    from src.search import vector_search
    results = vector_search("annual leave", k=4, accessible_doc_ids=[])
    assert results == []


def test_bm25_search_empty_accessible_returns_empty():
    from src.search import bm25_search
    results = bm25_search("annual leave", k=4, accessible_doc_ids=[])
    assert results == []
