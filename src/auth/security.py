"""
Password hashing (bcrypt) and JWT creation/validation (PyJWT).
"""

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_SECRET_KEY = None
_ALGORITHM = None
_EXPIRY_HOURS = None


def _load_jwt_config():
    global _SECRET_KEY, _ALGORITHM, _EXPIRY_HOURS
    if _SECRET_KEY is None:
        _SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "")
        _ALGORITHM = os.environ.get("JWT_ALGORITHM", "HS256")
        try:
            _EXPIRY_HOURS = int(os.environ.get("JWT_EXPIRY_HOURS", "24"))
        except ValueError:
            _EXPIRY_HOURS = 24
        if not _SECRET_KEY:
            raise RuntimeError("JWT_SECRET_KEY environment variable is not set.")


def hash_password(plaintext: str) -> str:
    """Hash a plaintext password with bcrypt. Returns utf-8 string."""
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(plaintext.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plaintext: str, hashed: str) -> bool:
    """Verify plaintext password against stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plaintext.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def create_token(user_id: str, username: str, role: str) -> str:
    """Create a signed JWT for the given user. Returns token string."""
    _load_jwt_config()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "iat": now,
        "exp": now + timedelta(hours=_EXPIRY_HOURS),
    }
    token = jwt.encode(payload, _SECRET_KEY, algorithm=_ALGORITHM)
    # PyJWT 2.x returns str directly
    return token if isinstance(token, str) else token.decode("utf-8")


def decode_token(token: str) -> Optional[dict]:
    """
    Decode and validate a JWT token.
    Returns payload dict or None if invalid/expired.
    """
    _load_jwt_config()
    try:
        payload = jwt.decode(token, _SECRET_KEY, algorithms=[_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        logger.debug("JWT token expired.")
        return None
    except jwt.InvalidTokenError as exc:
        logger.debug("JWT invalid: %s", exc)
        return None

