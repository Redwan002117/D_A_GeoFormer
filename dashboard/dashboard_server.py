"""Dual-Axis GeoFormer dashboard: training-run history + new-sample intake.

Run:
    uvicorn dashboard.dashboard_server:app --reload --port 8080

Reads/writes the same Neon Postgres DB that train.py optionally logs to
(db/db_logger.py) -- see db/schema.sql for the tables. Requires DATABASE_URL
(picked up from .env in the project root, same as train.py).

Two jobs:
1. Serve every training run + its per-epoch history for charting, with the
   class-coverage collapse flag surfaced explicitly (a bare F1 number can
   hide total class failure -- see docs/MANUAL.md S12.3).
2. Accept new pre/post image-pair uploads ("enter new samples"), store them,
   and run inference against the current best checkpoint -- either
   immediately (if a checkpoint is available and the pair is small) or left
   'pending' for a background pass.

Also deployable read-only to Vercel (see docs/VERCEL_DEPLOYMENT.md) for the
run-history/analytics half of this file -- Vercel's filesystem is read-only
outside /tmp, so upload storage doesn't work there and is disabled rather
than silently broken; inference (dashboard/process_samples.py) needs a real
GPU/CPU + the checkpoint file anyway and was never going to run in a
serverless function. IS_VERCEL detects this automatically (Vercel sets the
VERCEL env var on every deployment) -- nothing to configure by hand.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

import psycopg2
import psycopg2.extras
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
IS_VERCEL = bool(os.environ.get("VERCEL"))
SAMPLES_DIR = Path("/tmp/sample_uploads") if IS_VERCEL else BASE_DIR / "dashboard" / "sample_uploads"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Dual-Axis GeoFormer Dashboard")


def _database_url() -> str:
    # db/env.py decodes .env by BOM (UTF-8 / UTF-16 / legacy cp1252) and lets
    # the real environment win. The old inline read_text() parser assumed
    # UTF-8 and silently failed on a UTF-16 .env -- see db/env.py's docstring.
    import sys

    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    from db.env import database_url

    url = database_url()
    if url:
        return url
    raise RuntimeError("DATABASE_URL not set and no .env found -- see README for setup")


def get_conn():
    return psycopg2.connect(_database_url())


def _storage_backend() -> str:
    """'blob' when a Vercel Blob store is wired up, otherwise 'local'."""
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    try:
        from db import storage

        return "blob" if storage.blob_enabled() else "local"
    except Exception:  # noqa: BLE001 - storage is optional, never break reads
        return "local"


def _checkpoint_path() -> Path:
    return Path(os.environ.get("GEOFORMER_CHECKPOINT", str(BASE_DIR / "checkpoints" / "best.pt")))


def _inference_enabled() -> bool:
    # PyTorch + the checkpoint only exist on the machine that trains, never in
    # the deliberately lightweight Vercel function. Uploads there are still
    # accepted (they land in Blob) and stay 'pending' for process_samples.py.
    return not IS_VERCEL and _checkpoint_path().exists()


def _safe_upload_filename(filename: str | None) -> str:
    """Strip an uploaded file's name down to a safe basename before it ever
    touches a filesystem path.

    BUG THIS FIXES (real, exploitable): submit_sample() used to build
    `SAMPLES_DIR / f"{uuid}_pre_{pre.filename}"` directly from the
    client-supplied multipart filename with no sanitization. pathlib's `/`
    operator treats any "/" or "\\" in that string as real path separators,
    so a crafted filename like "../../../../evil.txt" resolves OUTSIDE
    SAMPLES_DIR entirely (confirmed: it lands in the project root, one
    level up from where uploads are supposed to live) -- a path-traversal
    arbitrary-file-write via the public upload form. Keep only the
    basename (Path(...).name already discards any directory components,
    "..” included) and further restrict it to a safe character set so no
    other path-meaningful character can sneak through either.
    """
    name = Path(filename or "upload").name  # discards any directory components, "." and ".." included
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "upload"


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/runs")
def list_runs():
    conn = get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            """
            SELECT r.id, r.run_name, r.model_type, r.data_source, r.notes, r.created_at,
                   r.metric_trustworthy, r.parent_run_id,
                   COUNT(e.id) AS n_epochs,
                   MAX(e.epoch) AS last_epoch,
                   MIN(e.val_loss) AS best_val_loss,
                   -- Latest epoch's own F1/coverage, via a LATERAL join on
                   -- the same indexed (run_id, epoch) pair -- lets the
                   -- frontend's "quick view" render straight from this one
                   -- query instead of fetching every run's full epoch
                   -- history (an N+1 pattern the dashboard used to do).
                   latest.f1_building, latest.f1_road, latest.f1_flooded,
                   latest.pred_images_building, latest.pred_images_road, latest.pred_images_flooded
            FROM training_runs r
            LEFT JOIN epoch_logs e ON e.run_id = r.id
            LEFT JOIN LATERAL (
                SELECT f1_building, f1_road, f1_flooded,
                       pred_images_building, pred_images_road, pred_images_flooded
                FROM epoch_logs
                WHERE run_id = r.id
                ORDER BY epoch DESC LIMIT 1
            ) latest ON true
            GROUP BY r.id, latest.f1_building, latest.f1_road, latest.f1_flooded,
                     latest.pred_images_building, latest.pred_images_road, latest.pred_images_flooded
            ORDER BY r.id
            """
        )
        rows = []
        for r in cur.fetchall():
            row = dict(r)
            if row.get("created_at") is not None:
                row["created_at"] = row["created_at"].isoformat()
            rows.append(row)
        return JSONResponse(rows)
    finally:
        conn.close()


@app.get("/api/runs/{run_id}/epochs")
def run_epochs(run_id: int):
    """A resumed run's OWN epoch_logs rows only start wherever it resumed
    from (e.g. v13 resumed from v12's checkpoint at epoch 16, so v13's own
    rows start at epoch 17) -- shown alone, that looked like the run had
    no history before that point, even though it's a real continuation of
    earlier training. Walks parent_run_id (set at DBLogger construction
    from the --resume'd checkpoint's own recorded run_name, see
    db/db_logger.py and train.py) back through this run's ancestry and
    merges every ancestor's epochs into one continuous series.

    A resume chain can BRANCH (v11 and v12 both resumed from v10's same
    checkpoint) -- walking parent_run_id from one specific run_id only
    ever visits that run's own real ancestors, never a sibling branch, so
    v13's chart shows v10 -> v12 -> v13, never v11's separate epochs.

    Where an ancestor and a descendant both logged the same epoch number
    (possible right at a resume point), the DESCENDANT's row wins -- it's
    the actual continuation; the ancestor's row for that epoch is what
    got superseded by resuming.
    """
    # BUG THIS FIXES (real, measured): get_conn() opens a fresh Postgres
    # connection per request (Neon's per-connection round-trip latency is
    # real, not negligible), and the original version of this endpoint
    # walked the ancestry chain with ONE ROUND TRIP PER HOP, then fetched
    # each ancestor's epochs with a SEPARATE round trip too -- a 3-run
    # chain took ~3.7s alone (measured directly), and the Analytics tab
    # fires this for every run in parallel (21 runs, 21 simultaneous new
    # connections), which stalled the whole page for 10+ seconds.
    # Collapsed to exactly 2 round trips total, regardless of chain depth:
    # one recursive CTE for the whole ancestry chain, one batched query
    # for every ancestor's epochs at once.
    conn = get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            """
            WITH RECURSIVE ancestry(id, depth) AS (
                SELECT id, 0 FROM training_runs WHERE id = %s
                UNION ALL
                SELECT tr.parent_run_id, a.depth + 1
                FROM ancestry a JOIN training_runs tr ON tr.id = a.id
                WHERE tr.parent_run_id IS NOT NULL AND a.depth < 50
            )
            SELECT id FROM ancestry ORDER BY depth DESC
            """,
            (run_id,),
        )
        chain_ids = [r["id"] for r in cur.fetchall()]  # oldest ancestor first, this run last
        if not chain_ids:
            raise HTTPException(404, f"No epoch data for run_id={run_id}")

        cur.execute(
            """
            SELECT run_id, epoch, train_loss, val_loss,
                   f1_background, f1_building, f1_road, f1_flooded,
                   pred_images_background, pred_images_building, pred_images_road, pred_images_flooded,
                   lr, epoch_seconds
            FROM epoch_logs WHERE run_id = ANY(%s) ORDER BY epoch
            """,
            (chain_ids,),
        )
        rows_by_run: dict[int, list[dict]] = {rid: [] for rid in chain_ids}
        for r in cur.fetchall():
            rows_by_run[r["run_id"]].append(dict(r))

        by_epoch: dict[int, dict] = {}
        for rid in chain_ids:
            this_run_rows = rows_by_run[rid]
            if not this_run_rows:
                continue
            # BUG THIS FIXES: an ancestor run (e.g. v12) can have LATER
            # epoch numbers than a still-training descendant (v13) has
            # reached so far -- v12 kept running for a while after v13
            # resumed from its epoch-16 checkpoint, so v12's own epoch 20
            # exists even though v13 hasn't logged its own epoch 20 yet.
            # Naively overwriting by epoch number left v12's DIVERGED
            # epoch-20 data (a different training trajectory after the
            # resume point) displayed as if it were v13's current state --
            # confirmed live: the dashboard showed "epoch 20" with numbers
            # that turned out to be v12's, while v13's own CSV log was
            # still only at epoch 19. A descendant's epoch range must
            # fully supersede its ancestor's from its own first epoch
            # onward, even for epoch numbers the descendant hasn't logged
            # YET -- showing nothing (a chart that stops at 19) is
            # correct; showing a foreign branch's epoch 20 is not.
            min_epoch = min(r["epoch"] for r in this_run_rows)
            for e in [k for k in by_epoch if k >= min_epoch]:
                del by_epoch[e]
            for r in this_run_rows:
                by_epoch[r["epoch"]] = {k: v for k, v in r.items() if k != "run_id"}

        if not by_epoch:
            raise HTTPException(404, f"No epoch data for run_id={run_id}")
        return JSONResponse([by_epoch[e] for e in sorted(by_epoch)])
    finally:
        conn.close()


@app.get("/api/stats/best")
def best_stats():
    """The best F1 any epoch of any run ever reached, per class -- one
    small indexed query per class instead of the dashboard's old approach
    (fetch every run's full epoch history to compute this client-side,
    an N+1 pattern that got slower every time a new run was added).

    BUG THIS FIXES (found by actually reading this endpoint's own output,
    not assumed correct because the query looked right): the first version
    had no WHERE on training_runs.metric_trustworthy, so it surfaced
    "building F1 0.999" from training_log_finetune256.csv -- a run logged
    BEFORE ConfusionAccumulator (see MANUAL.md S12.3), whose F1 numbers
    are a per-batch-averaging artifact, not real detection. Presenting
    that as this project's best real result would be exactly the kind of
    false positive the whole project exists to catch.
    """
    conn = get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        result = {}
        for cls in ("building", "road", "flooded"):
            cur.execute(
                f"""
                SELECT e.epoch, e.f1_{cls} AS f1, r.run_name
                FROM epoch_logs e JOIN training_runs r ON r.id = e.run_id
                WHERE e.f1_{cls} IS NOT NULL AND r.metric_trustworthy
                ORDER BY e.f1_{cls} DESC LIMIT 1
                """
            )
            row = cur.fetchone()
            result[cls] = dict(row) if row else None
        return JSONResponse(result)
    finally:
        conn.close()


@app.get("/api/status")
def system_status():
    """One small query behind the dashboard's telemetry strip.

    Reports the database clock plus the live row counts the UI shows in its
    header rail. Deliberately returns 200 with ``db: false`` instead of a
    5xx when Neon is unreachable -- the dashboard should render a degraded
    state with a real error message, not a generic failed fetch.
    """
    try:
        conn = get_conn()
    except Exception as e:  # noqa: BLE001 -- surface the real reason to the UI
        return JSONResponse({"db": False, "error": str(e)})
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT now() AS db_time,
                   (SELECT count(*) FROM training_runs) AS runs,
                   (SELECT count(*) FROM epoch_logs) AS epochs,
                   (SELECT count(*) FROM samples) AS samples,
                   (SELECT count(*) FROM samples WHERE status = 'pending') AS pending_samples,
                   (SELECT count(*) FROM artifacts) AS artifacts,
                   (SELECT count(*) FROM dataset_tiles) AS dataset_tiles
            """
        )
        db_time, runs, epochs, samples, pending, artifacts, tiles = cur.fetchone()
        return JSONResponse({
            "db": True,
            "db_time": db_time.isoformat(),
            "runs": runs,
            "epochs": epochs,
            "samples": samples,
            "pending_samples": pending,
            "artifacts": artifacts,
            "dataset_tiles": tiles,
        })
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"db": False, "error": str(e)})
    finally:
        conn.close()


@app.get("/api/config")
def config():
    """Tells the frontend what this deployment can actually do, so it can
    hide/disable the upload form instead of offering something that will
    fail.

    Uploads need somewhere durable to go: a connected Vercel Blob store works
    on Vercel too, while the local filesystem only works off-Vercel. Live
    inference additionally needs PyTorch + the checkpoint, which only exist on
    the training machine -- so a Vercel upload is stored and left 'pending'
    for `dashboard/process_samples.py` rather than pretending to run here.
    """
    backend = _storage_backend()
    return JSONResponse({
        "uploads_enabled": backend == "blob" or not IS_VERCEL,
        "test_status_enabled": not IS_VERCEL,
        "inference_enabled": _inference_enabled(),
        "storage": backend,
        "checkpoint": str(_checkpoint_path()),
    })


@app.get("/api/test-status")
def test_status():
    """Runs the real pytest suite on demand and reports the real result --
    genuine test stats, not a cached/fabricated badge. On-demand rather
    than polled: the suite takes ~10-15s, too slow to run every dashboard
    refresh tick. Disabled on Vercel (no pytest/torch in that deployment's
    deliberately lightweight dependency set -- see api/requirements.txt)."""
    if IS_VERCEL:
        raise HTTPException(501, "Test status isn't available on this deployment -- run locally.")
    import re
    import subprocess
    import time
    from datetime import datetime, timezone

    t0 = time.time()
    try:
        result = subprocess.run(
            ["python", "-m", "pytest", "tests/", "-q", "--tb=no"],
            cwd=str(BASE_DIR), capture_output=True, text=True, timeout=120,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Could not run the test suite: {e}")

    output = result.stdout + result.stderr
    m = re.search(r"(\d+) passed(?:, (\d+) failed)?", output)
    passed = int(m.group(1)) if m else None
    failed = int(m.group(2)) if m and m.group(2) else 0
    m_failed_only = re.search(r"(\d+) failed", output)
    if m_failed_only and not m:
        failed = int(m_failed_only.group(1))

    return JSONResponse({
        "passed": passed, "failed": failed,
        "total": (passed or 0) + failed,
        "exit_code": result.returncode,
        "duration_seconds": round(time.time() - t0, 1),
        "ran_at": datetime.now(timezone.utc).isoformat(),
    })


@app.get("/api/dataset")
def dataset_stats():
    """Tile counts by AOI, plus the real held-out (validation) count.

    Tries Postgres first (db/sync_dataset_tiles.py -- works from anywhere,
    including a deployment with no access to the local dataset directory, e.g.
    Vercel) and falls back to reading real_sn8_dataset_full/index.json
    directly if that table is empty (so a fresh local checkout works before
    anyone's run the sync script). The val split is the same md5-of-tile_id
    rule as SpaceNet8Dataset.split(), never a hardcoded number.
    """
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT aoi, COUNT(*) AS n,
                   COUNT(*) FILTER (WHERE split = 'val') AS n_val
            FROM dataset_tiles GROUP BY aoi ORDER BY 2 DESC
            """
        )
        rows = cur.fetchall()
        if rows:
            by_aoi = {aoi: n for aoi, n, _ in rows}
            held_out = sum(n_val for _, _, n_val in rows)
            return JSONResponse({
                "total_tiles": sum(by_aoi.values()),
                "held_out_tiles": held_out,
                "by_aoi": by_aoi,
                "source": "postgres",
            })
    finally:
        conn.close()

    index_path = BASE_DIR / "real_sn8_dataset_full" / "index.json"
    if not index_path.exists():
        return JSONResponse(
            {"error": "No dataset_tiles rows in Postgres, and real_sn8_dataset_full/index.json not "
                      "found locally either. Run prepare_real_data.py, then db/sync_dataset_tiles.py."},
            status_code=404,
        )
    data = json.loads(index_path.read_text())
    by_aoi: dict[str, int] = {}
    held_out = 0
    for entry in data:
        # BUG THIS WORKS AROUND: the earliest 202 tiles (Germany_Training_Public)
        # were downloaded before prepare_real_data.py started recording an
        # "aoi" field per entry, so they have no "aoi" key at all -- not an
        # empty string, absent. Since this dataset only ever has two AOIs and
        # every entry that DOES carry "aoi" says Louisiana-East, the missing
        # ones are Germany by elimination; label them as such rather than
        # lumping them into an opaque "unknown" bucket.
        aoi = entry.get("aoi", "Germany_Training_Public (legacy entry, predates the aoi field)")
        by_aoi[aoi] = by_aoi.get(aoi, 0) + 1
        tile_id = entry.get("tile_id", entry["pre"])
        if (int(hashlib.md5(str(tile_id).encode()).hexdigest(), 16) % 10_000) < 1_000:
            held_out += 1
    return JSONResponse({
        "total_tiles": len(data),
        "held_out_tiles": held_out,
        "by_aoi": by_aoi,
        "source": "local_index_json",
    })


@app.post("/api/samples")
async def submit_sample(pre: UploadFile = File(...), post: UploadFile = File(...)):
    """Accept a pre/post image pair, store it durably, and (when possible) run
    live inference.

    Storage is Vercel Blob when connected -- that works from the deployed
    function too, unlike the old code's blanket "no persistent storage on
    Vercel" refusal. Inference still only runs where PyTorch + the checkpoint
    exist; otherwise the sample is stored and left 'pending' with a note to
    run `python dashboard/process_samples.py`.
    """
    backend = _storage_backend()
    if backend == "local" and IS_VERCEL:
        raise HTTPException(
            501,
            "Sample uploads need object storage on this deployment. Connect a Vercel Blob "
            "store (`vercel storage connect <store>`) or run the dashboard locally.",
        )

    sample_uuid = uuid.uuid4().hex[:12]
    pre_name = f"{sample_uuid}_pre_{_safe_upload_filename(pre.filename)}"
    post_name = f"{sample_uuid}_post_{_safe_upload_filename(post.filename)}"
    pre_bytes = await pre.read()
    post_bytes = await post.read()

    if backend == "blob":
        from db import storage

        pre_ref = storage.upload_bytes(
            pre_bytes, f"samples/{pre_name}", content_type=pre.content_type or "application/octet-stream"
        )
        post_ref = storage.upload_bytes(
            post_bytes, f"samples/{post_name}", content_type=post.content_type or "application/octet-stream"
        )
        pre_path = post_path = None
    else:
        pre_path = SAMPLES_DIR / pre_name
        post_path = SAMPLES_DIR / post_name
        pre_path.write_bytes(pre_bytes)
        post_path.write_bytes(post_bytes)
        pre_ref = str(pre_path.relative_to(BASE_DIR))
        post_ref = str(post_path.relative_to(BASE_DIR))

    # Live inference, right here in the request -- not a "submit now, run
    # `process_samples.py` manually later" batch job. Best-effort: any
    # failure (no checkpoint yet, a corrupt image, an OOM on a huge upload)
    # leaves the sample 'pending' with the real reason recorded, rather than
    # failing the whole upload. `python dashboard/process_samples.py` remains
    # the worker path for samples stored from a deployment without torch.
    status, checkpoint_used, result_json, result_image, error_message = "pending", None, None, None, None
    if _inference_enabled():
        tmp_dir = None
        try:
            from dashboard.inference import run_inference, CHECKPOINT_PATH  # noqa: PLC0415

            if backend == "blob":
                tmp_dir = tempfile.TemporaryDirectory()
                pre_path = Path(tmp_dir.name) / pre_name
                post_path = Path(tmp_dir.name) / post_name
                pre_path.write_bytes(pre_bytes)
                post_path.write_bytes(post_bytes)

            result_json, png_bytes = run_inference(pre_path, post_path, CHECKPOINT_PATH)
            overlay_name = f"{sample_uuid}_overlay.png"
            if backend == "blob":
                from db import storage  # noqa: PLC0415

                result_image = storage.upload_bytes(png_bytes, f"samples/{overlay_name}", content_type="image/png")
            else:
                overlay_path = SAMPLES_DIR / overlay_name
                overlay_path.write_bytes(png_bytes)
                result_image = str(overlay_path.relative_to(BASE_DIR))
            status = "processed"
            checkpoint_used = str(CHECKPOINT_PATH)
        except FileNotFoundError:
            error_message = f"No checkpoint at {_checkpoint_path()} yet"
        except Exception as e:  # noqa: BLE001 - live inference must never break the upload itself
            error_message = str(e)
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
    else:
        error_message = (
            "Stored; live inference isn't available here. "
            "Run `python dashboard/process_samples.py` on the training machine to process it."
        )

    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO samples (pre_filename, post_filename, storage, status, checkpoint_used,
                                  result_json, result_image, error_message, processed_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                    CASE WHEN %s = 'processed' THEN now() ELSE NULL END)
            RETURNING id
            """,
            (pre_ref, post_ref, backend, status, checkpoint_used,
             json.dumps(result_json) if result_json else None, result_image,
             error_message, status),
        )
        sample_id = cur.fetchone()[0]
        conn.commit()
    finally:
        conn.close()

    if status == "processed":
        note = "Live detection complete."
    elif backend == "blob" and not IS_VERCEL:
        note = (f"Stored in object storage, but live detection couldn't run ({error_message}). "
                "Run `python dashboard/process_samples.py` once a checkpoint is available.")
    else:
        note = error_message
    return JSONResponse({
        "sample_id": sample_id,
        "status": status,
        "storage": backend,
        "result": result_json,
        "result_image": result_image if (result_image or "").startswith("http") else (
            f"/uploads/{Path(result_image).name}" if result_image else None
        ),
        "note": note,
    })


@app.get("/api/samples")
def list_samples():
    conn = get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT * FROM samples ORDER BY id DESC LIMIT 100")
        rows = []
        for r in cur.fetchall():
            row = dict(r)
            for key in ("submitted_at", "processed_at"):
                if row.get(key) is not None:
                    row[key] = row[key].isoformat()
            # result_image is either a Blob URL (stored by a deployment / a
            # local run with storage configured) or a filesystem path relative
            # to BASE_DIR (older rows, or offline local mode). Only the latter
            # needs rewriting to the /uploads mount -- absolute URLs are
            # already directly renderable by <img src>.
            if row.get("result_image") and not str(row["result_image"]).startswith(("http://", "https://")):
                row["result_image"] = f"/uploads/{Path(row['result_image']).name}"
            rows.append(row)
        return JSONResponse(rows)
    finally:
        conn.close()


@app.get("/api/artifacts")
def list_artifacts():
    """Training artifacts (checkpoints, logs, plots) uploaded to object storage."""
    conn = get_conn()
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        try:
            cur.execute(
                """
                SELECT id, run_id, run_name, kind, filename, url, size_bytes, created_at
                FROM artifacts ORDER BY created_at DESC, id DESC LIMIT 200
                """
            )
        except psycopg2.errors.UndefinedTable:
            conn.rollback()
            return JSONResponse([])
        rows = []
        for r in cur.fetchall():
            row = dict(r)
            if row.get("created_at") is not None:
                row["created_at"] = row["created_at"].isoformat()
            rows.append(row)
        return JSONResponse(rows)
    finally:
        conn.close()


app.mount("/uploads", StaticFiles(directory=str(SAMPLES_DIR)), name="uploads")
