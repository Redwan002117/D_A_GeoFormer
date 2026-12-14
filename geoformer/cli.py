"""``geoformer`` command line: the GPU-machine client for this project.

Subcommands
-----------
doctor   environment report (Python, torch/CUDA, deps, DB, Blob, disk, data)
init     write DATABASE_URL / BLOB_READ_WRITE_TOKEN to a dotenv file
data     download SpaceNet-8 tiles (and optionally sync the tile table)
train    run train.py with a GPU/local/smoke preset, auto-upload artifacts
sync     upload checkpoints/logs to Vercel Blob (and optionally re-sync tiles)
samples  process pending sample uploads with the local checkpoint
watch    keep processing pending samples as they arrive
up       the whole pipeline in one command: doctor -> data -> train -> samples

The CLI deliberately wraps the existing scripts instead of reimplementing
them: train.py stays the one training loop, prepare_real_data.py the one
downloader, and so on. Every subcommand ends by printing the exact underlying
command it ran, so nothing becomes hidden behind an opaque wrapper.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import uvicorn

from geoformer.worker import app as worker_app, WORKER_PYTHON, WORKER_TOKEN

BASE_DIR = Path(__file__).resolve().parent.parent

DASHBOARD_URL = os.environ.get("GEOFORMER_DASHBOARD_URL", "https://geoformer.vercel.app")

# Recipes match docs/TRAINING_COMPUTE.md. They are only *defaults*: anything
# after the subcommand that this CLI doesn't recognise is forwarded verbatim to
# the underlying script, and train.py's argparse lets later values win -- so
# `geoformer train --preset gpu --epochs 20` really trains 20 epochs.
PRESETS: dict[str, list[str]] = {
    "gpu": [
        "--data-dir", "real_sn8_dataset_full",
        "--image-size", "256",
        "--batch-size", "16",
        "--grad-accum", "2",
        "--amp",
        "--epochs", "200",
        "--lr", "5e-4",
        "--tversky-alpha", "0.15",
        "--tversky-beta", "0.85",
        "--oversample-rare-classes",
        "--class-weights", "1,2,2,4",
        "--checkpoint-metric", "min_f1",
        "--augment",
        "--freeze-backbone-epochs", "3",
        "--separate-flood-head",
        "--pretrained-backbone", "efficientnet_b0",
    ],
    "local": [
        "--data-dir", "real_sn8_dataset",
        "--image-size", "128",
        "--batch-size", "2",
        "--epochs", "10",
        "--lr", "2e-4",
    ],
    "smoke": [
        "--epochs", "1",
        "--image-size", "64",
        "--batch-size", "2",
        "--synthetic-train-size", "4",
        "--synthetic-val-size", "2",
        "--checkpoint-dir", "_smoke_ckpt",
        "--log-csv", "_smoke_log.csv",
    ],
}


# --------------------------------------------------------------------------
# small helpers (kept pure/testable)
# --------------------------------------------------------------------------


def flag_value(tokens: list[str], flag: str) -> str | None:
    """Value of ``--flag value`` or ``--flag=value`` in a token list."""
    for i, token in enumerate(tokens):
        if token == flag and i + 1 < len(tokens):
            return tokens[i + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def build_train_argv(
    preset: str,
    extra: list[str] | None = None,
    *,
    upload: bool = True,
    python: str | None = None,
) -> list[str]:
    """The exact ``train.py`` invocation a preset expands to.

    Preset flags come first, forwarded user flags last, because argparse's
    default ``store`` action keeps the *last* occurrence -- that is what makes
    ``--epochs 10`` override the preset's 200 without any special parsing.
    """
    extra = list(extra or [])
    argv = [python or sys.executable, str(BASE_DIR / "train.py"), *PRESETS[preset]]
    if upload and "--upload-artifacts" not in extra:
        argv.append("--upload-artifacts")
    argv.extend(extra)
    return argv


def build_data_argv(extra: list[str] | None = None, *, python: str | None = None) -> list[str]:
    """``prepare_real_data.py`` with full-dataset defaults unless overridden."""
    extra = list(extra or [])
    argv = [python or sys.executable, str(BASE_DIR / "prepare_real_data.py")]
    if not any(t == "--aoi" or t.startswith("--aoi=") for t in extra):
        argv.extend(["--aoi", "all"])
    if not any(t == "--n-tiles" or t.startswith("--n-tiles=") for t in extra):
        argv.extend(["--n-tiles", "599"])
    if not any(t == "--out-dir" or t.startswith("--out-dir=") for t in extra):
        argv.extend(["--out-dir", "real_sn8_dataset_full"])
    argv.extend(extra)
    return argv


def build_sync_argv(extra: list[str] | None = None, *, python: str | None = None) -> list[str]:
    return [python or sys.executable, str(BASE_DIR / "db" / "upload_artifacts.py"), *list(extra or [])]


def build_samples_argv(extra: list[str] | None = None, *, python: str | None = None) -> list[str]:
    return [python or sys.executable, str(BASE_DIR / "dashboard" / "process_samples.py"), *list(extra or [])]


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


def _run(argv: list[str], *, env: dict[str, str] | None = None) -> int:
    print("$ " + " ".join(argv), flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    try:
        return subprocess.run(argv, cwd=BASE_DIR, env=merged).returncode
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 127


def _cuda() -> tuple[bool, str]:
    try:
        import torch
    except Exception as e:  # noqa: BLE001 - doctor must never crash
        return False, f"torch not importable: {e}"
    if not torch.cuda.is_available():
        return False, f"torch {torch.__version__} (CPU only)"
    try:
        name = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        name = "CUDA device"
    return True, f"torch {torch.__version__} on {name}"


def _free_gb(path: Path) -> float:
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return 0.0


def _pending_sample_count() -> int | None:
    """Cheap poll used by ``watch`` so an idle loop doesn't import torch."""
    try:
        import psycopg2

        from db.env import database_url

        url = database_url()
        if not url:
            return None
        with psycopg2.connect(url, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM samples WHERE status = 'pending'")
                return int(cur.fetchone()[0])
    except Exception:  # noqa: BLE001 - watch keeps running; it just can't see
        return None


def _verify_db(url: str) -> tuple[bool, str]:
    try:
        import psycopg2
    except ImportError:
        return False, "psycopg2 is not installed (run `pip install -r requirements.txt`)"
    try:
        with psycopg2.connect(url, connect_timeout=8) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True, "connected"
    except Exception as e:  # noqa: BLE001
        return False, str(e).strip().splitlines()[0][:200]


def _verify_blob() -> tuple[bool, str]:
    try:
        from db import storage

        if not storage.blob_enabled():
            return False, "BLOB_READ_WRITE_TOKEN is not set"
        url = storage.upload_bytes(
            b"geoformer doctor healthcheck",
            f"healthcheck/doctor-{os.getpid()}.txt",
            content_type="text/plain",
        )
        storage.delete_url(url)
        return True, "upload/download/delete ok"
    except Exception as e:  # noqa: BLE001
        return False, str(e)[:200]


def _db_source_note() -> str | None:
    """Warn when `.env.local` shadows `.env` with a different database."""
    try:
        from db.env import env_sources

        sources = env_sources("DATABASE_URL")
    except Exception:  # noqa: BLE001
        return None
    if len(sources) < 2:
        return None
    (first_path, first_value), (second_path, second_value) = sources[0], sources[1]
    if first_value == second_value:
        return None
    return (f"{first_path.name} shadows {second_path.name} with a DIFFERENT DATABASE_URL "
            f"(effective: {_host(first_value)}; {second_path.name}: {_host(second_value)}). "
            f"Remove the stale line or write to {first_path.name}.")


def _host(url: str) -> str:
    return url.split("@")[-1].split("/")[0] if "@" in url else "?"


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------


def collect_checks(data_dir: str, *, online: bool, require_cuda: bool) -> list[Check]:
    checks: list[Check] = []

    py_ok = sys.version_info >= (3, 10)
    checks.append(Check("Python", "ok" if py_ok else "fail",
                        f"{sys.version.split()[0]} (need >= 3.10)"))

    required = ["train.py", "model.py", "requirements.txt", "dashboard/dashboard_server.py"]
    missing = [rel for rel in required if not (BASE_DIR / rel).exists()]
    checks.append(Check("Repository", "ok" if not missing else "fail",
                        "all core files present" if not missing else f"missing: {', '.join(missing)}"))

    cuda, cuda_detail = _cuda()
    checks.append(Check("PyTorch / CUDA", "ok" if cuda else ("fail" if require_cuda else "warn"),
                        cuda_detail + ("" if cuda else " -- GPU preset needs a CUDA build of torch")))

    import importlib.util

    dep_missing = [m for m in ("psycopg2", "timm", "numpy", "PIL") if importlib.util.find_spec(m) is None]
    checks.append(Check("Dependencies", "ok" if not dep_missing else "fail",
                        "psycopg2, timm, numpy, pillow" if not dep_missing
                        else f"missing: {', '.join(dep_missing)} (pip install -r requirements.txt)"))

    from db.env import database_url

    db_url = database_url()
    if not db_url:
        checks.append(Check("Database", "warn",
                            "DATABASE_URL not set -- epochs will only go to the CSV (dashboard stays empty)"))
    elif online:
        ok, detail = _verify_db(db_url)
        checks.append(Check("Database", "ok" if ok else "fail", f"{_host(db_url)}: {detail}"))
    else:
        checks.append(Check("Database", "ok", f"configured for {_host(db_url)} (use --online to connect)"))
    shadow = _db_source_note()
    if shadow:
        checks.append(Check("Env precedence", "warn", shadow))

    try:
        from db import storage

        if not storage.blob_enabled():
            raise RuntimeError("BLOB_READ_WRITE_TOKEN is not set")
        if online:
            ok, detail = _verify_blob()
            checks.append(Check("Object storage", "ok" if ok else "fail", detail))
        else:
            checks.append(Check("Object storage", "ok",
                                "Blob token set (use --online for a roundtrip test)"))
    except Exception as e:  # noqa: BLE001
        checks.append(Check("Object storage", "warn",
                            f"{e} -- training still runs, but checkpoints stay local"))

    free = _free_gb(BASE_DIR)
    disk_status = "ok" if free >= 10 else ("warn" if free >= 3 else "fail")
    checks.append(Check("Disk", disk_status, f"{free:.1f} GB free (801-tile dataset + checkpoints need ~10 GB)"))

    full = BASE_DIR / data_dir
    index = full / "index.json"
    if index.is_file():
        try:
            n = len(json.loads(index.read_text(encoding="utf-8")))
            checks.append(Check("Dataset", "ok", f"{data_dir}: {n} tiles"))
        except Exception as e:  # noqa: BLE001
            checks.append(Check("Dataset", "warn", f"{index} unreadable: {e}"))
    else:
        checks.append(Check("Dataset", "warn",
                            f"{data_dir}/index.json not found -- run: geoformer data"))

    ckpt = BASE_DIR / "checkpoints" / "best.pt"
    checks.append(Check("Checkpoint", "ok" if ckpt.exists() else "warn",
                        f"{ckpt} ({ckpt.stat().st_size / 1e6:.0f} MB)" if ckpt.exists()
                        else "no checkpoints/best.pt yet -- inference stays queued"))
    return checks


def _print_checks(checks: list[Check]) -> None:
    labels = {"ok": " OK ", "warn": "WARN", "fail": "FAIL"}
    width = max(len(c.name) for c in checks)
    for c in checks:
        print(f"[{labels[c.status]}] {c.name.ljust(width)}  {c.detail}")
    fails = sum(1 for c in checks if c.status == "fail")
    warns = sum(1 for c in checks if c.status == "warn")
    print(f"\n{fails} failure(s), {warns} warning(s).")


def cmd_doctor(args: argparse.Namespace, extra: list[str]) -> int:
    checks = collect_checks(args.data_dir, online=args.online, require_cuda=args.require_cuda)
    if args.json:
        print(json.dumps([c.__dict__ for c in checks], indent=2))
    else:
        _print_checks(checks)
    return 1 if any(c.status == "fail" for c in checks) else 0


# --------------------------------------------------------------------------
# init
# --------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace, extra: list[str]) -> int:
    from db.env import ENV_PATH, _read_dotenv_file, set_dotenv_values

    target = Path(args.file) if args.file else ENV_PATH
    db_url = args.db_url or os.environ.get("GEOFORMER_DB_URL") or os.environ.get("DATABASE_URL")
    blob = args.blob_token or os.environ.get("BLOB_READ_WRITE_TOKEN")

    if not args.non_interactive:
        if not db_url:
            db_url = input("DATABASE_URL (Neon/Postgres connection string, Enter to skip): ").strip() or None
        if not blob:
            blob = getpass.getpass("BLOB_READ_WRITE_TOKEN (hidden, Enter to skip): ").strip() or None

    values: dict[str, str] = {}
    if db_url:
        if not db_url.startswith(("postgresql://", "postgres://")):
            print("error: DATABASE_URL must start with postgresql:// or postgres://", file=sys.stderr)
            return 2
        values["DATABASE_URL"] = db_url
    if blob:
        values["BLOB_READ_WRITE_TOKEN"] = blob
    if not values:
        print("Nothing to write: pass --db-url and/or --blob-token (or set "
              "GEOFORMER_DB_URL / BLOB_READ_WRITE_TOKEN).", file=sys.stderr)
        return 2

    to_write: dict[str, str] = {}
    for key, value in values.items():
        existing = _read_dotenv_file(target, key)
        if existing and not args.force:
            if existing == value:
                print(f"{key}: already configured in {target.name} (unchanged)")
            else:
                print(f"{key}: {target.name} already has a DIFFERENT value -- keeping it. "
                      f"Use --force to replace it.")
            continue
        to_write[key] = value

    if to_write:
        set_dotenv_values(to_write, target)
        print(f"Wrote {', '.join(sorted(to_write))} to {target}")
    else:
        print("No changes written.")

    if not args.no_verify:
        effective_db = values.get("DATABASE_URL")
        if effective_db:
            ok, detail = _verify_db(effective_db)
            print(f"{'OK' if ok else 'WARN'} Database check: {detail}")
        if "BLOB_READ_WRITE_TOKEN" in values:
            ok, detail = _verify_blob()
            print(f"{'OK' if ok else 'WARN'} Blob check: {detail}")
        shadow = _db_source_note()
        if shadow:
            print(f"! {shadow}")
    print("\nNext: geoformer doctor --online  (and then: geoformer up)")
    return 0


# --------------------------------------------------------------------------
# data / train / sync / samples / watch / up
# --------------------------------------------------------------------------


def cmd_data(args: argparse.Namespace, extra: list[str]) -> int:
    rc = _run(build_data_argv(extra))
    if rc != 0:
        return rc
    data_dir = flag_value(extra, "--out-dir") or "real_sn8_dataset_full"
    if args.sync_dataset:
        return _run([sys.executable, str(BASE_DIR / "db" / "sync_dataset_tiles.py"),
                     "--data-dir", data_dir, "--val-fraction", str(args.val_fraction)])
    print(f"\nDataset ready in {data_dir}. Sync tile counts to the dashboard with:\n"
          f"  geoformer data --sync-dataset --out-dir {data_dir}")
    return 0


def cmd_train(args: argparse.Namespace, extra: list[str]) -> int:
    preset_data_dir = flag_value(PRESETS[args.preset], "--data-dir")
    data_dir = flag_value(extra, "--data-dir") or preset_data_dir
    if data_dir and not (BASE_DIR / data_dir).is_dir():
        print(f"error: {data_dir}/ not found.\n"
              f"Download it first: geoformer data --out-dir {data_dir}", file=sys.stderr)
        return 2

    cuda, detail = _cuda()
    if args.preset == "gpu" and not cuda and not args.allow_cpu:
        print(f"error: preset 'gpu' needs CUDA, but {detail}.\n"
              f"Use --preset local, or --allow-cpu to train anyway on CPU.", file=sys.stderr)
        return 2

    argv = build_train_argv(args.preset, extra, upload=not args.no_upload and args.preset != "smoke")
    if args.dry_run:
        print(" ".join(argv))
        return 0

    env = {"GEOFORMER_NO_DB": "1"} if args.preset == "smoke" else None
    rc = _run(argv, env=env)
    if rc != 0:
        return rc

    print(f"\nRun finished. Dashboard: {DASHBOARD_URL}")
    if args.no_upload:
        print("Artifacts were not uploaded (--no-upload). Run `geoformer sync` when ready.")
    else:
        print("Checkpoints/logs were uploaded by --upload-artifacts (a warning is printed when "
              "BLOB_READ_WRITE_TOKEN is missing).")
    if args.process_samples:
        ckpt_dir = flag_value(extra, "--checkpoint-dir") or "checkpoints"
        return cmd_samples(argparse.Namespace(), ["--checkpoint", str(Path(ckpt_dir) / "best.pt")])
    return 0


def cmd_sync(args: argparse.Namespace, extra: list[str]) -> int:
    if args.dataset:
        data_dir = args.data_dir or flag_value(extra, "--data-dir") or "real_sn8_dataset_full"
        rc = _run([sys.executable, str(BASE_DIR / "db" / "sync_dataset_tiles.py"),
                   "--data-dir", data_dir])
        if rc != 0:
            return rc
    rc = _run(build_sync_argv(extra))
    if rc == 0:
        print(f"\nArtifacts are listed at {DASHBOARD_URL} (Dataset tab).")
    return rc


def cmd_samples(args: argparse.Namespace, extra: list[str]) -> int:
    return _run(build_samples_argv(extra))


def cmd_watch(args: argparse.Namespace, extra: list[str]) -> int:
    checkpoint = args.checkpoint
    samples_args = [*extra]
    if checkpoint and not any(t == "--checkpoint" or t.startswith("--checkpoint=") for t in samples_args):
        samples_args.extend(["--checkpoint", checkpoint])
    print(f"Watching for pending samples every {args.interval:g}s "
          f"(checkpoint {checkpoint}). Ctrl+C to stop.")
    while True:
        pending = _pending_sample_count()
        stamp = datetime.now().strftime("%H:%M:%S")
        if pending is None:
            print(f"[{stamp}] could not reach the database -- will retry", flush=True)
        elif pending == 0:
            print(f"[{stamp}] no pending samples", flush=True)
        else:
            print(f"[{stamp}] {pending} pending sample(s) -- processing", flush=True)
            _run(build_samples_argv(samples_args))
        if args.once:
            return 0 if pending is not None else 1
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
            return 0


def cmd_up(args: argparse.Namespace, extra: list[str]) -> int:
    data_dir = args.data_dir
    planned: list[str] = []

    checks = collect_checks(data_dir, online=not args.dry_run, require_cuda=(args.preset == "gpu"))
    _print_checks(checks)
    fails = [c for c in checks if c.status == "fail"]
    if fails and not args.force:
        print("\nFix the failures above (or rerun with --force to continue anyway).", file=sys.stderr)
        return 1

    if not args.skip_data and not (BASE_DIR / data_dir / "index.json").is_file():
        data_args = ["--out-dir", data_dir, "--n-tiles", str(args.n_tiles), "--aoi", args.aoi]
        planned.append(" ".join(build_data_argv(data_args)))
        if not args.dry_run:
            rc = _run(build_data_argv(data_args))
            if rc != 0:
                return rc
            rc = _run([sys.executable, str(BASE_DIR / "db" / "sync_dataset_tiles.py"),
                       "--data-dir", data_dir])
            if rc != 0:
                return rc
    elif not args.dry_run:
        # Keep held-out counts current even when the data was downloaded earlier.
        _run([sys.executable, str(BASE_DIR / "db" / "sync_dataset_tiles.py"),
              "--data-dir", data_dir])

    train_extra = [*extra]
    if not any(t == "--data-dir" or t.startswith("--data-dir=") for t in train_extra):
        train_extra.extend(["--data-dir", data_dir])
    train_argv = build_train_argv(args.preset, train_extra, upload=not args.no_upload)
    planned.append(" ".join(train_argv))
    if not args.skip_samples:
        planned.append(" ".join(build_samples_argv([])))

    if args.dry_run:
        print("\nPlanned commands:")
        for line in planned:
            print("  " + line)
        return 0

    rc = _run(train_argv)
    if rc != 0:
        return rc
    if not args.skip_samples:
        rc = cmd_samples(argparse.Namespace(), [])
        if rc != 0:
            return rc
    print(f"\nAll done. Dashboard: {DASHBOARD_URL}")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="geoformer",
        description="One-command client for training/processing on a GPU machine and syncing "
                    "results to Neon + Vercel Blob.",
        epilog="Unknown flags are forwarded to the underlying script, e.g. "
               "`geoformer train --preset gpu --epochs 20 --resume checkpoints/last.pt`.",
    )
    parser.add_argument("--version", action="version", version="geoformer 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", help="check Python, torch/CUDA, deps, DB, Blob, disk, data")
    p.add_argument("--data-dir", default="real_sn8_dataset_full")
    p.add_argument("--online", action="store_true", help="connect to Neon and round-trip a Blob object")
    p.add_argument("--require-cuda", action="store_true", help="treat CPU-only torch as a failure")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("init", help="write DATABASE_URL / BLOB_READ_WRITE_TOKEN to a dotenv file")
    p.add_argument("--db-url", default=None)
    p.add_argument("--blob-token", default=None)
    p.add_argument("--file", default=None, help="dotenv path (default: .env in the repo root)")
    p.add_argument("--force", action="store_true", help="replace existing different values")
    p.add_argument("--non-interactive", action="store_true")
    p.add_argument("--no-verify", action="store_true", help="skip the online DB/Blob checks")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("data", help="download SpaceNet-8 tiles (full dataset by default)")
    p.add_argument("--sync-dataset", action="store_true", help="also update dataset_tiles in Neon")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("train", help="run train.py with a preset and upload artifacts afterwards")
    p.add_argument("--preset", choices=sorted(PRESETS), default="gpu")
    p.add_argument("--no-upload", action="store_true", help="skip the post-run Blob upload")
    p.add_argument("--allow-cpu", action="store_true", help="let the gpu preset fall back to CPU")
    p.add_argument("--dry-run", action="store_true", help="print the train.py command only")
    p.add_argument("--process-samples", action="store_true", help="process queued samples afterwards")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("sync", help="upload checkpoints/logs to Vercel Blob")
    p.add_argument("--dataset", action="store_true", help="also update dataset_tiles in Neon")
    p.add_argument("--data-dir", default=None)
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("samples", help="process pending sample uploads")
    p.set_defaults(func=cmd_samples)

    p = sub.add_parser("watch", help="keep processing pending samples as they arrive")
    p.add_argument("--interval", type=float, default=120)
    p.add_argument("--once", action="store_true")
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("up", help="doctor -> data -> train -> samples, in one command")
    p.add_argument("--preset", choices=sorted(PRESETS), default="gpu")
    p.add_argument("--data-dir", default="real_sn8_dataset_full")
    p.add_argument("--aoi", default="all")
    p.add_argument("--n-tiles", type=int, default=599)
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-samples", action="store_true")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--force", action="store_true", help="continue even when doctor reports failures")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_up)

    p = sub.add_parser("worker", help="run local dashboard-driven training worker")
    p.add_argument("--mode", choices=["webhook", "poll"], default="webhook",
                   help="webhook: receive dashboard POSTs; poll: poll dashboard for tasks")
    p.add_argument("--host", default="0.0.0.0", help="bind host")
    p.add_argument("--port", type=int, default=8765, help="bind port")
    p.add_argument("--interval", type=float, default=30.0,
                   help="poll interval seconds (poll mode only)")
    p.set_defaults(func=cmd_worker)
    return parser


def cmd_worker(args: argparse.Namespace, extra: list[str]) -> int:
    import uvicorn

    from geoformer.worker import app, WORKER_PYTHON

    # Map CLI args to env vars for the worker module
    os.environ["GEOFORMER_WORKER_MODE"] = args.mode
    os.environ["GEOFORMER_WORKER_HOST"] = args.host
    os.environ["GEOFORMER_WORKER_PORT"] = str(args.port)
    os.environ["GEOFORMER_POLL_INTERVAL"] = str(args.interval)

    print(f"[worker] Starting geoformer-worker on {args.host}:{args.port} (mode={args.mode})")
    print(f"[worker] Repo: {BASE_DIR}")
    print(f"[worker] Python: {WORKER_PYTHON}")
    print(f"[worker] Dashboard: {DASHBOARD_URL}")
    if WORKER_TOKEN:
        print(f"[worker] Token auth: enabled")
    else:
        print(f"[worker] Token auth: disabled (set GEOFORMER_WORKER_TOKEN to require auth)")
    print(f"[worker] Webhook URL: http://{args.host}:{args.port}/webhook/train")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    return args.func(args, extra)


if __name__ == "__main__":
    raise SystemExit(main())
