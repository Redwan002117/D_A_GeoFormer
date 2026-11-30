"""Single source of truth for reading DATABASE_URL (and other .env values).

Why this exists
---------------
Every DB-touching script used to have its own copy of:

    for line in env_path.read_text().splitlines():
        if line.startswith("DATABASE_URL"): ...

That silently fails when `.env` is UTF-16 (a real state this repo ended up in
after being saved by a Windows editor): `read_text()` defaults to UTF-8, UTF-16
bytes decode without error into NUL-padded text, the first line becomes
``"\\ufeffD\\x00A\\x00T..."`` and ``startswith("DATABASE_URL")`` is False. The
result was a "DATABASE_URL not set and no .env found" error even though `.env`
plainly existed -- and every /api/* dashboard route returning HTTP 500.

Decode by BOM instead of assuming an encoding, accept an optional ``export``
prefix, and strip surrounding quotes. Environment variables still win over the
file so Vercel/CI settings are never shadowed by a stale local `.env`.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
# `vercel env pull` writes development variables (BLOB_READ_WRITE_TOKEN and
# the Neon integration's DATABASE_URL) to .env.local. Read it first so local
# code sees the same storage/database wiring the deployed function does.
ENV_LOCAL_PATH = BASE_DIR / ".env.local"
_ENV_FILES = (ENV_LOCAL_PATH, ENV_PATH)


def _decode(raw: bytes) -> str:
    """Decode dotenv bytes regardless of how the editor saved them."""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # Legacy Windows-1252 / latin-1 file: never crash on the last byte.
        return raw.decode("latin-1")


def read_dotenv(key: str, default: str | None = None) -> str | None:
    """Return ``key`` from ``.env.local`` or ``.env``, or ``default`` if absent.

    ``.env.local`` (Vercel's own dev-variable file) wins over ``.env``, the
    same precedence Vercel's tooling uses.
    """
    for env_path in _ENV_FILES:
        value = _read_dotenv_file(env_path, key)
        if value is not None:
            return value
    return default


def _read_dotenv_file(env_path: Path, key: str) -> str | None:
    if not env_path.is_file():
        return None
    try:
        text = _decode(env_path.read_bytes())
    except OSError:
        return None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        return value or None
    return None


def get_env(key: str, default: str | None = None) -> str | None:
    """Environment variable first (Vercel/CI), then the local .env file."""
    return os.environ.get(key) or read_dotenv(key, default)


def database_url() -> str | None:
    """The Postgres connection string, or None when it isn't configured."""
    return get_env("DATABASE_URL")
