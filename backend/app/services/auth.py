"""Local accounts: argon2 password hashes and opaque login tokens.

The browser gets a random token in an HTTP-only cookie; only its SHA-256 is stored,
so a leaked database cannot be replayed as a login. Tokens expire after
`session_days` and are deleted on logout.
"""
from __future__ import annotations

import hashlib
import re
import secrets
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from ..db import Database
from .appdb import live_profile_id

_ph = PasswordHasher()
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 8


class AuthError(ValueError):
    pass


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def register(db: Database, username: str, password: str) -> dict:
    username = username.strip()
    if not USERNAME_RE.match(username):
        raise AuthError("Username must be 3-32 characters: letters, digits, '.', '_' or '-'.")
    if len(password) < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    if db.query_one("SELECT 1 FROM users WHERE username=?", (username,)):
        raise AuthError("That username is taken.")
    with db.write_lock:
        cur = db.execute("INSERT INTO users(username, password_hash) VALUES (?,?)",
                         (username, _ph.hash(password)))
        uid = cur.lastrowid
        db.execute("INSERT INTO profiles(id, user_id, mode, name) VALUES (?,?,?,?)",
                   (live_profile_id(uid), uid, "live", "My memory"))
    return {"id": uid, "username": username}


def authenticate(db: Database, username: str, password: str) -> dict:
    row = db.query_one("SELECT id, username, password_hash FROM users WHERE username=?",
                       (username.strip(),))
    if row is None:
        _ph.hash(password)  # similar timing whether or not the user exists
        raise AuthError("Wrong username or password.")
    try:
        _ph.verify(row["password_hash"], password)
    except (VerificationError, InvalidHashError):
        raise AuthError("Wrong username or password.") from None
    return {"id": row["id"], "username": row["username"]}


def create_token(db: Database, user_id: int, days: int) -> str:
    token = secrets.token_urlsafe(32)
    db.execute("INSERT INTO auth_tokens(token_hash, user_id, expires_at) VALUES (?,?,?)",
               (_hash_token(token), user_id, (_now() + timedelta(days=days)).isoformat()))
    return token


def user_for_token(db: Database, token: str | None) -> dict | None:
    if not token:
        return None
    row = db.query_one(
        "SELECT u.id, u.username, t.expires_at FROM auth_tokens t JOIN users u ON u.id=t.user_id "
        "WHERE t.token_hash=?", (_hash_token(token),))
    if row is None or datetime.fromisoformat(row["expires_at"]) < _now():
        return None
    return {"id": row["id"], "username": row["username"]}


def revoke_token(db: Database, token: str | None) -> None:
    if token:
        db.execute("DELETE FROM auth_tokens WHERE token_hash=?", (_hash_token(token),))
