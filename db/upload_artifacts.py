"""Upload training outputs (checkpoints, CSV logs, plots) to Vercel Blob.

Training runs on a local/GPU machine, but the deployed dashboard can't see
that machine's disk. This copies the artifacts that matter into object
storage and records each one in the `artifacts` table so the dashboard can
list exactly what exists in the bucket.

Usage:
    python db/upload_artifacts.py                       # best.pt, last.pt, log, plots
    python db/upload_artifacts.py --all-checkpoints     # + every epoch_N.pt
    python db/upload_artifacts.py --checkpoint-dir checkpoints_baseline
    python db/upload_artifacts.py --files checkpoints/best.pt demo_output.png
    python db/upload_artifacts.py --dry-run

Requires BLOB_READ_WRITE_TOKEN (run `vercel storage connect <store>` once, then
`vercel env pull`). Nothing is uploaded when the token is missing.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from db import storage  # noqa: E402
from db.env import database_url  # noqa: E402


def _safe_run_name(run_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", run_name).strip("._") or "run"


def _kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth", ".ckpt"}:
        return "checkpoint"
    if suffix in {".csv", ".log", ".json", ".txt"}:
        return "log"
    if suffix in {".png", ".jpg", ".jpeg", ".svg", ".webp"}:
        return "plot"
    return "other"


def default_files(
    checkpoint_dir: str | Path = "checkpoints",
    log_csv: str | Path = "training_log.csv",
    include_epochs: bool = False,
    include_plots: bool = True,
) -> list[Path]:
    ckpt_dir = BASE_DIR / checkpoint_dir if not Path(checkpoint_dir).is_absolute() else Path(checkpoint_dir)
    files: list[Path] = []
    for name in ("best.pt", "last.pt"):
        p = ckpt_dir / name
        if p.is_file():
            files.append(p)
    if include_epochs:
        files.extend(sorted(ckpt_dir.glob("epoch_*.pt")))

    log = BASE_DIR / log_csv if not Path(log_csv).is_absolute() else Path(log_csv)
    if log.is_file():
        files.append(log)

    if include_plots:
        files.extend(sorted(BASE_DIR.glob("*.png")))

    # De-duplicate while keeping order.
    seen: set[Path] = set()
    return [p for p in files if not (p in seen or seen.add(p))]


def _record(run_name: str, path: Path, url: str, size: int) -> None:
    """Best-effort DB row; the upload itself is the important part."""
    try:
        import psycopg2

        url_db = database_url()
        if not url_db:
            return
        conn = psycopg2.connect(url_db)
        try:
            cur = conn.cursor()
            cur.execute("SELECT id FROM training_runs WHERE run_name = %s", (run_name,))
            row = cur.fetchone()
            run_id = row[0] if row else None
            cur.execute(
                """
                INSERT INTO artifacts (run_id, run_name, kind, filename, url, size_bytes)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (url) DO UPDATE SET
                    run_id = EXCLUDED.run_id,
                    run_name = EXCLUDED.run_name,
                    kind = EXCLUDED.kind,
                    filename = EXCLUDED.filename,
                    size_bytes = EXCLUDED.size_bytes
                """,
                (run_id, run_name, _kind(path), path.name, url, size),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001 - never lose an upload over bookkeeping
        print(f"  (warning: could not record {path.name} in Postgres: {e})")


def upload_files(files: list[Path], run_name: str, dry_run: bool = False) -> list[tuple[Path, str]]:
    if not files:
        print("No artifacts found to upload.")
        return []
    if not storage.blob_enabled():
        raise SystemExit(
            "BLOB_READ_WRITE_TOKEN is not set. Connect a Blob store first:\n"
            "  vercel storage connect geoformer-artifacts --auth token --add-rw-token\n"
            "  vercel env pull .env.local"
        )

    prefix = f"runs/{_safe_run_name(run_name)}"
    uploaded: list[tuple[Path, str]] = []
    for path in files:
        size = path.stat().st_size
        if dry_run:
            print(f"[dry-run] {path} -> {prefix}/{path.name} ({size / 1e6:.1f} MB)")
            continue
        print(f"uploading {path.name} ({size / 1e6:.1f} MB) ...", flush=True)
        url = storage.upload_file(path, f"{prefix}/{path.name}")
        _record(run_name, path, url, size)
        uploaded.append((path, url))
        print(f"  -> {url}")
    return uploaded


def upload_training_artifacts(
    checkpoint_dir: str | Path = "checkpoints",
    log_csv: str | Path = "training_log.csv",
    run_name: str | None = None,
    include_epochs: bool = False,
    include_plots: bool = True,
    dry_run: bool = False,
) -> list[tuple[Path, str]]:
    """Convenience entry point used by `train.py --upload-artifacts`."""
    name = run_name or Path(log_csv).name
    files = default_files(checkpoint_dir, log_csv, include_epochs, include_plots)
    return upload_files(files, name, dry_run)


def main() -> None:
    p = argparse.ArgumentParser(description="Upload training artifacts to Vercel Blob")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--log-csv", default="training_log.csv")
    p.add_argument("--run-name", default=None, help="Run label/DB run_name (default: CSV filename)")
    p.add_argument("--all-checkpoints", action="store_true", help="Include every epoch_N.pt snapshot")
    p.add_argument("--no-plots", action="store_true", help="Skip root-level *.png plots")
    p.add_argument("--files", nargs="*", default=None, help="Explicit files instead of the defaults")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.files:
        files = [BASE_DIR / f if not Path(f).is_absolute() else Path(f) for f in args.files]
        files = [f for f in files if f.is_file()]
    else:
        files = default_files(args.checkpoint_dir, args.log_csv, args.all_checkpoints, not args.no_plots)
    upload_files(files, args.run_name or Path(args.log_csv).name, args.dry_run)


if __name__ == "__main__":
    main()
