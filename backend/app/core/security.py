"""Password hashing, JWT, and at-rest encryption for platform tokens (R9)."""
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from cryptography.fernet import Fernet

from app.core.config import get_env


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode(), hashed.encode())
    except ValueError:
        return False


def create_access_token(user_id: int, role: str) -> str:
    env = get_env()
    payload = {
        "sub": str(user_id),
        "role": role,
        "exp": datetime.now(UTC) + timedelta(hours=env.jwt_expire_hours),
    }
    return jwt.encode(payload, env.jwt_secret, algorithm="HS256")


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, get_env().jwt_secret, algorithms=["HS256"])


def create_media_token(project_id: int, hours: int = 4) -> str:
    """Short-lived, project-scoped token for <video>/<img> URLs, which cannot send a Bearer header.
    Signed with a derived key so it can never be used as an access token."""
    payload = {"pid": project_id, "scope": "media", "exp": datetime.now(UTC) + timedelta(hours=hours)}
    return jwt.encode(payload, get_env().jwt_secret + ":media", algorithm="HS256")


def decode_media_token(token: str) -> dict:
    return jwt.decode(token, get_env().jwt_secret + ":media", algorithms=["HS256"])


def _fernet() -> Fernet:
    key = get_env().token_encryption_key
    if not key:
        raise RuntimeError("TOKEN_ENCRYPTION_KEY is not set")
    return Fernet(key.encode())


def encrypt_secret(value: str) -> str:
    return _fernet().encrypt(value.encode()).decode()


def decrypt_secret(value: str) -> str:
    return _fernet().decrypt(value.encode()).decode()
