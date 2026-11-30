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


def env_sources(key: str) -> list[tuple[Path, str]]:
    """Every dotenv file that defines ``key``, in precedence order.

    Lets `geoformer doctor` explain which file actually wins (e.g. a stale
    `.env.local` from `vercel env pull` shadowing a `.env` pointed at the
    production branch) instead of only reporting the resolved value.
    """
    found: list[tuple[Path, str]] = []
    for env_path in _ENV_FILES:
        value = _read_dotenv_file(env_path, key)
        if value is not None:
            found.append((env_path, value))
    return found


def _quote_env_value(value: str) -> str:
    """Quote a dotenv value only when its characters require it.

    The reader strips surrounding single/double quotes but performs no escape
    processing, so a value containing *both* quote styles is rejected loudly
    rather than written in a form that would round-trip incorrectly.
    """
    if value == "":
        return '""'
    if not any(ch in value for ch in " \t#\"'"):
        return value
    if '"' in value and "'" in value:
        raise ValueError("dotenv value contains both single and double quotes; refusing to write it")
    quote = "'" if '"' in value else '"'
    return f"{quote}{value}{quote}"


def set_dotenv_values(values: dict[str, str], path: str | Path | None = None) -> Path:
    """Create or update dotenv keys without disturbing the rest of the file.

    Existing lines keep their order and comments; matching keys are replaced
    in place and new keys are appended. Written as UTF-8 without a BOM and
    with owner-only permissions on POSIX -- this file holds a database
    password and a Blob write token.
    """
    target = Path(path) if path is not None else ENV_PATH
    lines: list[str] = []
    if target.is_file():
        try:
            lines = _decode(target.read_bytes()).splitlines()
        except OSError:
            lines = []

    pending = {str(k): str(v) for k, v in values.items()}
    output: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        name = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            body = stripped[len("export "):].lstrip() if stripped.startswith("export ") else stripped
            name = body.split("=", 1)[0].strip()
        if name in pending:
            output.append(f"{name}={_quote_env_value(pending.pop(name))}")
        else:
            output.append(raw)

    if pending:
        if output and output[-1].strip():
            output.append("")
        output.extend(f"{k}={_quote_env_value(v)}" for k, v in pending.items())

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")
    if os.name != "nt":
        target.chmod(0o600)
    return target
