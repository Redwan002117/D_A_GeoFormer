"""Object storage for sample images, prediction overlays and training artifacts.

Uses **Vercel Blob** (`BLOB_READ_WRITE_TOKEN`, provisioned by
`vercel storage connect`). The dashboard uploads submitted sample pairs and
result overlays here, and `db/upload_artifacts.py` stores checkpoints/logs
after a training run, so nothing important depends on a single machine's
filesystem.

Deliberately stdlib-only (`urllib`): `api/requirements.txt` is kept light so
the Vercel function stays under the Python bundle limit -- no `vercel-blob`
SDK needed for the handful of REST calls used here.

When no token is configured every helper reports "not enabled" so callers can
fall back to the local `dashboard/sample_uploads/` directory during offline
development instead of crashing.
"""
from __future__ import annotations

import json
import mimetypes
import urllib.parse
import urllib.request
from pathlib import Path

BLOB_API = "https://blob.vercel-storage.com"
API_VERSION = "7"
_TIMEOUT = 300


def blob_token() -> str | None:
    """The Blob read-write token, from the environment or a dotenv file."""
    from db.env import get_env

    return get_env("BLOB_READ_WRITE_TOKEN")


def blob_enabled() -> bool:
    return bool(blob_token())


def is_blob_url(value: str | None) -> bool:
    return bool(value) and str(value).startswith(("http://", "https://"))


def _content_type(path: str | Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def upload_bytes(
    data: bytes,
    pathname: str,
    *,
    content_type: str = "application/octet-stream",
    overwrite: bool = True,
) -> str:
    """Upload ``data`` under ``pathname`` and return its public URL.

    ``overwrite=True`` (the default) replaces an existing blob at the same
    pathname, which is what checkpoint re-uploads want. Pass ``overwrite=False``
    to let Blob add a random suffix instead.
    """
    token = blob_token()
    if not token:
        raise RuntimeError(
            "BLOB_READ_WRITE_TOKEN is not set -- connect a Vercel Blob store "
            "(`vercel storage connect <store>`) or unset storage to use local files."
        )

    pathname = str(pathname).lstrip("/")
    url = f"{BLOB_API}/{urllib.parse.quote(pathname, safe='/')}"
    headers = {
        "authorization": f"Bearer {token}",
        "x-api-version": API_VERSION,
        "x-content-type": content_type,
        "x-add-random-suffix": "0" if overwrite else "1",
    }
    if overwrite:
        headers["x-allow-overwrite"] = "1"

    req = urllib.request.Request(url, data=data, headers=headers, method="PUT")
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload["url"]


def upload_file(local_path: str | Path, pathname: str | None = None, **kwargs) -> str:
    path = Path(local_path)
    data = path.read_bytes()
    return upload_bytes(
        data,
        pathname or path.name,
        content_type=_content_type(path, kwargs.pop("content_type", None)),
        **kwargs,
    )


def download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        return resp.read()


def download_to(url: str, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(download_bytes(url))
    return dest


def delete_url(url: str) -> bool:
    """Delete one blob. Returns False (not raises) when storage isn't configured."""
    token = blob_token()
    if not token:
        return False
    req = urllib.request.Request(
        f"{BLOB_API}/delete",
        data=json.dumps({"urls": [url]}).encode("utf-8"),
        headers={
            "authorization": f"Bearer {token}",
            "x-api-version": API_VERSION,
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        resp.read()
    return True
