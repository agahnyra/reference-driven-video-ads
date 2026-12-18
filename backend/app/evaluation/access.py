"""Participant access links and admin media tokens for the blind evaluation screens (F4 design §7).

Coders and raters are pseudonymous and have no app account. Each one gets a signed link
``/eval/<token>``: an HS256 JWT signed with a key derived from JWT_SECRET (``:evaluation``), so it can never be
used as an access token or a media token and vice versa. The token carries the participant id and a random
nonce stored in ``evaluation.participant.token_nonce``; rotating the nonce revokes every earlier link.
"""
from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta

import jwt

from app.core.config import get_env
from app.core.rules import load_settings

PARTICIPANT_SCOPE = "eval-participant"
ADMIN_SCOPE = "eval-admin"


class AccessError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _key() -> str:
    return get_env().jwt_secret + ":evaluation"


def new_nonce() -> str:
    return secrets.token_urlsafe(12)


def participant_token(participant_id: int, nonce: str) -> str:
    days = load_settings("evaluation").get("access_link")["days_valid"]
    payload = {"ppid": participant_id, "n": nonce, "scope": PARTICIPANT_SCOPE,
               "exp": datetime.now(UTC) + timedelta(days=days)}
    return jwt.encode(payload, _key(), algorithm="HS256")


def admin_media_token(sample_id: int) -> str:
    hours = load_settings("evaluation").get("access_link")["admin_media_hours"]
    payload = {"sid": sample_id, "scope": ADMIN_SCOPE, "exp": datetime.now(UTC) + timedelta(hours=hours)}
    return jwt.encode(payload, _key(), algorithm="HS256")


def decode(token: str) -> dict:
    try:
        payload = jwt.decode(token, _key(), algorithms=["HS256"])
    except jwt.ExpiredSignatureError as e:
        raise AccessError(401, "this link has expired; ask the researcher for a new one") from e
    except jwt.PyJWTError as e:
        raise AccessError(401, "invalid evaluation link") from e
    if payload.get("scope") not in (PARTICIPANT_SCOPE, ADMIN_SCOPE):
        raise AccessError(401, "invalid evaluation link")
    return payload
