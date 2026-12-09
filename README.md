# Dual-Axis GeoFormer â€” Flood Segmentation Architecture Prototype

**Real, runnable PyTorch code for the architecture proposed in the thesis:**
*"Dual-Axis GeoFormer: Exploiting Global-Local Dependencies for Multiclass Flood Segmentation of Narrow Infrastructure via MaxViT."*

This repository contains a complete, end-to-end pipeline that takes **two photos of the same place** (one before a flood, one after) and produces a color-coded map showing **background, buildings, roads, and flooded areas**. It includes:

- A Siamese MaxViT-style encoder with block (local) + grid (global) attention
- A bi-temporal Difference Module that highlights what changed between the two images
- A U-shaped decoder with skip connections
- A 4-channel Geo-Head that classifies every pixel
- Phase 4 post-processing that reconnects broken roads using the model's own attention map
- **Automatic flood detection + warning system** (NEW): warns when the flooded area crosses a threshold you choose
- A deployable FastAPI inference API (`serve.py`) with Docker support
- A real-data downloader for SpaceNet-8 (public S3 bucket, no AWS credentials needed)
- A 120-test pytest suite

> âš ï¸ **Honest scope note:** This is a **working architecture prototype**, not a validated flood detector for emergency use. The default model is randomly initialized (untrained). It proves the pipeline runs correctly end-to-end, but it has not been trained on enough real flood data to be trusted for life-safety decisions. See the "What's real vs. simplified" table below.

---

## Table of Contents

1. [What's real vs. simplified](#whats-real-vs-simplified)
2. [How it works (plain English)](#how-it-works-plain-english)
3. [Architecture overview](#architecture-overview)
4. [Installation â€” step by step](#installation---step-by-step)
5. [Quickstart commands](#quickstart-commands)
6. [Auto flood detection + warnings](#auto-flood-detection--warnings-new)
7. [Running the demo](#running-the-demo)
8. [Training on synthetic data](#training-on-synthetic-data)
9. [Training on real SpaceNet-8 data](#training-on-real-spacenet-8-data)
10. [Evaluating a trained model](#evaluating-a-trained-model)
11. [Deploying the inference API](#deploying-the-inference-api)
12. [File reference â€” every file explained](#file-reference---every-file-explained)
13. [Package reference â€” every dependency](#package-reference---every-dependency)
14. [Troubleshooting](#troubleshooting)
15. [How to update to a newer version](#how-to-update-to-a-newer-version)
16. [Resources: training data, samples, demos](#resources-training-data-samples-demos)
17. [FAQ](#faq)
18. [Citation](#citation)

---

## What's real vs. simplified â€” say this when you present

| Component | This prototype | Full thesis system |
|-----------|---------------|-------------------|
| Block + grid attention mechanism | **Real** â€” implemented from the MaxViT paper's design | Same |
| Encoder size | ~24.5M params (CPU-tractable, randomly initialized) | MaxViT-Base, ImageNet-21k pretrained (~120M params, via `timm`) |
| Training (synthetic) | **Real** â€” pipeline-validation run, loss decreases, checkpoints save/load | â€” |
| Training (real SpaceNet-8) | **Real data, honest negative result** â€” small samples don't converge | Full benchmark training |
| Diff module, U-decoder, Geo-Head | **Real** â€” runs end to end | Same design |
| Phase 4 (skeleton + attention-guided bridging) | **Real** â€” reads the model's own grid-attention map | Same |
| Auto flood detection + warnings | **Real** â€” severity bands, threshold-based alerts, webhook/email/log | â€” |
| Deployment | **Real** â€” FastAPI + Docker, runs on any cloud | Same, pointed at a real-data checkpoint |
| Real-photo test | **Real photo run** â€” robustness check, not accuracy evidence | Trained + evaluated on real imagery |

**The honest one-line summary:**
> *"The architecture, the real training loop, and the real-SpaceNet-8 data pipeline all work end-to-end. What's missing is enough real data and compute to fully converge â€” which is exactly the thesis's own next milestone."*

---

## How it works (plain English)

1. **You provide two images** of the same location: a "before" photo (dry) and an "after" photo (during/after a flood).
2. **The model compares them** using a shared encoder (Siamese network) that looks at both images with the same set of "eyes."
3. **A Difference Module** computes `|before âˆ’ after|` at every layer, highlighting exactly what changed.
4. **A U-shaped decoder** turns those differences into a color-coded pixel map:
   - âšª Background (dry ground)
   - ðŸ¢ Building
   - ðŸ›£ï¸ Road
   - ðŸŒŠ Flooded
5. **Phase 4 post-processing** uses the model's own attention map to reconnect roads that got broken by floodwater.
6. **Auto flood detection** calculates what percentage of the image is predicted as flooded. If it crosses your threshold (default 5%), a warning is issued (LOW / MEDIUM / HIGH severity) and can be sent to a log file, webhook, or email.

**Output:** a color map, per-class percentages, and an optional flood warning.

---

## Architecture overview

```
pre-event image â”€â”€â”€â”€â”
                    â”œâ”€â–º Siamese MaxViT Encoder (shared weights) â”€â”€â–º per-stage features
post-event image â”€â”€â”€â”˜                                                â”‚
                    â”œâ”€â–º DiffModule: |F_pre âˆ’ F_post| fused with F_post
                    â”œâ”€â–º U-shaped Decoder with skip connections
                    â””â”€â–º Geo-Head: 4-class logits (background, building, road, flooded)
                                                    â”‚
                                                    â”œâ”€â–º grid_saliency map (Phase 4 input)
                                                    â””â”€â–º compute_flood_score() â†’ flood % + warning
```

Key design choices:
- **Siamese encoder:** same weights process pre and post images, so differences are real changes, not encoder inconsistency.
- **Grid (strided) attention:** every layer has full-image reach at linear cost â€” a flood cue on one side can attend to a road on the other side in one layer.
- **Tversky loss:** penalizes missed floods more than false alarms (a missed flood is a worse operational error).
- **Separate flood head (optional):** decouples "flooded" from the joint 4-way softmax so it gets its own gradient pathway.

---

## Installation â€” step by step

### Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | Tested on 3.14. No GPU-specific build needed. |
| pip | any recent | Ships with Python. |
| Disk space | ~2 GB free | PyTorch alone is ~800 MBâ€“2 GB depending on platform. |
| RAM | 8 GB+ recommended | Training at full 256px with large batches can use a lot of memory. |
| GPU | optional | Everything auto-detects CUDA and falls back to CPU. Nothing requires a GPU. |
| Git | optional | Only needed to clone the repo. |
| Docker | optional | Only needed for the deployment path. |

### Step 1 â€” Get the code

```bash
git clone https://github.com/Redwan002117/D_A_GeoFormer.git
cd D_A_GeoFormer
```

If you don't have `git`, download the ZIP from GitHub and extract it instead.

### Step 2 â€” Create a virtual environment (recommended)

This keeps this project's packages separate from everything else on your computer.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks the script, run PowerShell as Administrator once and execute:
```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then retry activation.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You'll know it worked when your prompt shows `(.venv)`.

### Step 3 â€” Install dependencies

```bash
pip install -r requirements.txt
```

This installs PyTorch, NumPy, SciPy, scikit-image, Matplotlib, Pillow, FastAPI, Uvicorn, pytest, psycopg2-binary, and timm (about 40 packages total). It may take a few minutes.

> **Want a CUDA build of PyTorch?** `requirements.txt` pins `torch>=2.0` without a platform-specific index, so pip installs the default wheel (CPU-only on many setups). To get CUDA, install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/) for your CUDA version, then run `pip install -r requirements.txt` â€” pip will see torch is already satisfied and skip it.

### Step 4 â€” Verify the install

Run these in order. Each should complete without errors:

```bash
python model.py
# Expected: logits: (1, 4, 256, 256), grid_saliency: (1, 8, 8), parameters: 24,548,740

python losses.py
# Expected: Tversky loss on random tensors: <some float>

python postprocess.py
# Expected: Endpoints found, gaps bridged: 1

python -m pytest tests/ -v
# Expected: all 118 tests PASSED
```

If all four pass, your install is good.

---

## One-command setup on a training machine (`geoformer` CLI)

The dashboard runs on Vercel, but training needs a real CPU/GPU machine. Instead
of running setup, download, train, upload and sample-processing commands by
hand, install the repo once and use the `geoformer` client:

**Windows PowerShell** (one line, from a fresh shell):

```powershell
irm https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.ps1 | iex
```

**Linux / macOS / Colab**:

```bash
curl -fsSL https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.sh | bash
```

Both scripts clone/update the repo, create a virtualenv (skip with
`GEOFORMER_VENV=0` on Colab), install the requirements and the CLI, write
`DATABASE_URL` / `BLOB_READ_WRITE_TOKEN` to `.env` when those environment
variables are set, and finish by running `geoformer doctor`. They are safe to
re-run.

Then, from the checkout:

```bash
geoformer doctor --online     # Python, torch/CUDA, deps, Neon, Blob, disk, data
geoformer init                # interactive: write DB URL + Blob token to .env
geoformer data                # download all 801 labeled SpaceNet-8 tiles
geoformer up --preset gpu     # doctor -> data -> train -> process samples
geoformer watch               # keep processing dashboard uploads
geoformer sync                # upload checkpoints/logs without retraining
```

`geoformer train --preset gpu --epochs 20` forwards anything it doesn't
recognise to `train.py`, so the full flag set is still available. Use
`--preset local` for the 24-tile CPU recipe or `--preset smoke` for a
one-epoch pipeline check. Every command prints the exact underlying
`python ...` invocation it ran.

On Windows without activating the venv, use `.\geoformer.cmd ...`; everywhere
else `python -m geoformer ...` works. See
[docs/TRAINING_COMPUTE.md](docs/TRAINING_COMPUTE.md) for the hardware
trade-offs.

---

## Run the dashboard locally

The dashboard is the same FastAPI app Vercel serves (`api/index.py`); running it
directly gives you the live UI, the REST API, live sample inference and the
on-demand test runner.

```powershell
# Windows PowerShell, from the repo root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn dashboard.dashboard_server:app --reload --port 8080
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn dashboard.dashboard_server:app --reload --port 8080
```

Open <http://127.0.0.1:8080>. The UI reads everything live from Neon via
`DATABASE_URL` in `.env`; without it the page still loads but every table shows
the offline/degraded state.

Useful endpoints while it runs:

| URL | What it returns |
| --- | --- |
| `/api/status` | DB clock and live row counts (runs, epochs, samples, artifacts, tiles) |
| `/api/runs` | Training runs with latest-epoch aggregates |
| `/api/runs/{id}/epochs` | Full per-epoch history for one run |
| `/api/samples` | Recent sample records + result images |
| `/api/dataset` | SpaceNet-8 tile catalogue / held-out split |
| `/api/artifacts` | Checkpoints, logs and plots in object storage |

Local-only niceties: uploaded samples are processed in place with the current
checkpoint, and the **Run tests now** button executes the real pytest suite.
Use `--host 0.0.0.0` if you need to reach it from another machine on your LAN.

If you only want the one-command worker (download → train → sync), see the
`geoformer` section above. The deployed dashboard at
<https://geoformer.vercel.app> is read-only for inference because the Vercel
function has no PyTorch checkpoint; uploads there are queued for
`python dashboard/process_samples.py`.

---

## Quickstart commands

```bash
# 1. Synthetic pipeline-validation training (reproduces sample_outputs/training_curve.png)
python train.py --epochs 30 --batch-size 4 --image-size 128 \
                 --synthetic-train-size 120 --synthetic-val-size 24 --lr 1e-3

# 2. Real SpaceNet-8 data (no AWS account needed â€” public bucket)
python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset
python train.py --data-dir real_sn8_dataset --resume checkpoints/last.pt \
                 --epochs 50 --image-size 256 --batch-size 2 --lr 2e-4

# 3. Demo (prints flood warning if flooded pixels cross threshold)
python demo.py

# 4. Real-photo robustness check
python real_image_demo.py

# 5. Run the inference API locally
uvicorn serve:app --port 8000
# Then: curl -F "pre=@pre.jpg" -F "post=@post.jpg" http://localhost:8000/predict

# 6. Run the test suite
python -m pytest tests/ -v
```

---

## Auto flood detection + warnings (NEW)

The system can **automatically detect flooding and warn you** when the flooded area crosses a threshold you choose.

### How detection works

After the model compares your before/after photos, it calculates what percentage of pixels are predicted as "flooded" (class 3). If that percentage is at or above your warning threshold, it triggers a warning:

| Flooded area | Severity | What it means |
|-------------|----------|---------------|
| Under 5% | None | No significant flooding detected |
| 5% â€“ 20% | Low | Some water detected; worth checking |
| 20% â€“ 50% | Medium | Significant flooding; take seriously |
| Over 50% | High | Extensive flooding; urgent attention needed |

### Where warnings appear

| Interface | What you see |
|-----------|-------------|
| `demo.py` | Prints `FLOOD WARNING (SEVERITY): X.X% of pixels predicted as flooded.` to the terminal |
| `serve.py` `/predict` | JSON includes `flood_detected`, `flood_percentage`, `severity`, and `warning` fields |
| `alerts.py` | Can append to a log file, POST to a webhook, or send SMTP email |

### Setting the warning threshold

Default is **5%**. Change it with an environment variable:

```bash
# Windows PowerShell
$env:FLOOD_WARNING_THRESHOLD="10"
uvicorn serve:app --port 8000

# macOS / Linux
export FLOOD_WARNING_THRESHOLD=10
uvicorn serve:app --port 8000
```

### Example API response (with flood detected)

```json
{
  "model_status": "loaded checkpoints/best.pt (model_type=geoformer, trained on: real_sn8_dataset)",
  "class_pixel_fractions": {"background": 0.746, "building": 0.05, "road": 0.08, "flooded": 0.124},
  "flood_detected": true,
  "flood_percentage": 12.4,
  "severity": "medium",
  "warning": "FLOOD WARNING: 12.4% of the area shows flood evidence (threshold: 5.0%, severity: medium).",
  "overlay_png_base64": "..."
}
```

### Alert channels (`alerts.py`)

Configure via environment variables (all optional â€” log file is on by default):

| Env var | Purpose | Default |
|---------|---------|---------|
| `FLOOD_WARNING_THRESHOLD` | Flood % that triggers a warning | `5.0` |
| `FLOOD_ALERT_LOG` | Path to append warning logs | `flood_alerts.log` |
| `FLOOD_ALERT_WEBHOOK_URL` | URL to POST warning JSON to | (none) |
| `FLOOD_ALERT_EMAIL_FROM` | Sender email for SMTP | (none) |
| `FLOOD_ALERT_EMAIL_TO` | Recipient email(s), comma-separated | (none) |
| `FLOOD_ALERT_SMTP_HOST` | SMTP host | (none) |
| `FLOOD_ALERT_SMTP_PORT` | SMTP port | `587` |
| `FLOOD_ALERT_SMTP_USER` | SMTP username | (none) |
| `FLOOD_ALERT_SMTP_PASS` | SMTP password | (none) |
| `FLOOD_ALERT_SMTP_TLS` | Use STARTTLS | `true` |

All alert dispatch is **best-effort** â€” a webhook or email failure never crashes the main prediction flow.

---

## Running the demo

```bash
python demo.py
```

This:
1. Builds the model (uses random starting weights if `checkpoints/best.pt` doesn't exist â€” normal on first run).
2. Generates a synthetic before/after scene (road, buildings, flooded region).
3. Runs it through the model end-to-end.
4. Runs Phase 4 post-processing (skeleton + attention-guided road bridging).
5. Prints a flood warning if flooded pixels cross the threshold.
6. Saves `demo_output.png` with 6 explanation panels.

Open `demo_output.png` to see every stage: inputs, raw prediction, attention map, and bridged output.

---

## Training on synthetic data

Synthetic training uses procedurally generated scenes â€” no download needed. It proves the pipeline works (loss goes down, checkpoints save, metrics compute) but is **not** real flood data.

```bash
python train.py --epochs 30 --batch-size 4 --image-size 128 \
                 --synthetic-train-size 120 --synthetic-val-size 24 --lr 1e-3
```

Key flags:
- `--epochs` â€” number of training epochs
- `--batch-size` â€” samples per batch (lower = less memory)
- `--image-size` â€” tile resolution (lower = less memory)
- `--lr` â€” learning rate
- `--checkpoint-metric` â€” `val_loss` (default), `mean_f1`, or `min_f1` (strictest against class collapse)
- `--class-weights` â€” per-class loss weights, e.g. `1,3,1,5` for background,building,road,flooded
- `--amp` â€” CUDA mixed precision (fp16), ~2x faster and ~40% less GPU memory
- `--grad-accum N` â€” accumulate N micro-batches per optimizer step (effective batch = `--batch-size * N`)
- `--upload-artifacts` â€” upload `best.pt`/`last.pt`, the CSV log and plots to Vercel Blob after training

Outputs: `checkpoints/best.pt`, `checkpoints/last.pt`, `training_log.csv`.

---

## Training on real SpaceNet-8 data

SpaceNet-8 provides real labeled aerial tiles from the 2021 Germany flood and Louisiana-East AOIs. The bucket is public â€” **no AWS account or credentials needed.**

### Step 1 â€” Download real data

```bash
python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset
```

- `--n-tiles` â€” tiles per AOI (start with 24, scale to 100â€“300 for serious training)
- `--aoi` â€” `Germany_Training_Public`, `Louisiana-East_Training_Public`, or `all`
- `--append` â€” add to an existing dataset instead of overwriting

This produces `real_sn8_dataset/` with `pre/`, `post/`, `mask/` folders and `index.json`.

### Step 2 â€” Train on it

```bash
python train.py --data-dir real_sn8_dataset --image-size 256 --epochs 60 --batch-size 2 --lr 2e-4
```

On a CUDA GPU add `--amp` (mixed precision, ~2x faster) and use `--grad-accum`
to reach a larger effective batch without more VRAM. Training does **not** run
on Vercel â€” see [docs/TRAINING_COMPUTE.md](docs/TRAINING_COMPUTE.md) for
measured CPU timings, free/cheap GPU options, the full 801-tile recipe, and
the highest-return accuracy levers.

### Step 3 â€” Evaluate

```bash
python evaluate.py --checkpoint checkpoints/best.pt --data-dir real_sn8_dataset
```

> âš ï¸ **Honest note:** This project's own real-data experiments found that small real-data samples are not enough to reliably detect flooded buildings and roads (class collapse on building/flooded). The architecture works, but more real data and compute time are needed before it is a dependable flood detector. See `docs/MANUAL.md` for the full experimental log.

---

## Evaluating a trained model

```bash
python evaluate.py --checkpoint checkpoints/best.pt
python evaluate.py --checkpoint checkpoints/best.pt --data-dir real_sn8_dataset --held-out-only
```

Outputs per-class F1, ground-truth vs. predicted image counts, and mean loss. A "COLLAPSED" flag appears when a class is present in ground truth but never predicted.

You can also plot training curves:
```bash
python plot_training_curve.py --log-csv training_log.csv --out training_curve.png
```

---

## Deploying the inference API

### Run locally

```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
```

Then in another terminal:
```bash
curl -F "pre=@before.jpg" -F "post=@after.jpg" http://localhost:8000/predict
```

Visit `http://localhost:8000/health` to see what model is loaded.

### Run with Docker

```bash
docker build -t geoformer .
docker run -p 8000:8000 -e GEOFORMER_CHECKPOINT=checkpoints/best.pt geoformer
```

### Deploy to any cloud

The Docker image runs on AWS ECS/App Runner, GCP Cloud Run, Azure Container Apps, Railway, Render, Fly.io, or any VM that runs containers. See `docs/DEPLOYMENT.md` for platform-specific one-liners.

---

## File reference â€” every file explained

### Root level

| File | Purpose |
|------|---------|
| `model.py` | Core architecture: `DualAxisGeoFormer` (Siamese MaxViT encoder, DiffModule, U-decoder, Geo-Head) + `GeoFormerConfig` + `compute_flood_score()` |
| `train.py` | Training loop: dataloaders, losses, checkpointing, EMA, resume, flood-head patience, ConfusionAccumulator |
| `evaluate.py` | Loads a checkpoint and prints per-class F1, coverage, and mean loss |
| `demo.py` | End-to-end demo on a synthetic tile pair; saves `demo_output.png`; prints flood warnings |
| `real_image_demo.py` | Runs the pipeline on a real photograph (Katrina flooding, NIST image); robustness check only |
| `serve.py` | FastAPI inference API: `GET /health`, `POST /predict` with flood detection fields |
| `alerts.py` | **NEW** â€” flood detection scoring, severity bands, and best-effort alert dispatch (log, webhook, email) |
| `dataset.py` | `SyntheticFloodDataset` (built-in) and `SpaceNet8Dataset` (real data, with augmentation/copy-paste/mosaic) |
| `losses.py` | `TverskyLoss`, `AsymmetricUnifiedFocalLoss`, `RegionMutualInformationLoss`, `TopKLoss` |
| `postprocess.py` | Phase 4: `bridge_road_gaps` (attention-guided road reconnection), `suppress_isolated_flood_predictions` |
| `prepare_real_data.py` | Downloads real SpaceNet-8 tiles from public S3 bucket; rasterizes GeoJSON labels into masks |
| `baseline.py` | `SN8Baseline` â€” U-Net with ResNet-34 encoder, no bi-temporal fusion (comparison point) |
| `checkpoint_utils.py` | `load_checkpoint_model()` â€” loads checkpoints into the right model class, prefers EMA weights |
| `fix_index_pixel_counts.py` | One-time migration: recomputes `class_pixel_counts` from actual mask PNGs |
| `plot_training_curve.py` | Reads `training_log.csv` and plots loss + per-class F1 curves |
| `audit_data_quality.py` | Data-quality audit tool |
| `requirements.txt` | Python dependencies |
| `Dockerfile` | Container definition for the inference server |
| `.dockerignore` | Files excluded from Docker build |
| `.env.example` | Template for `DATABASE_URL` (Neon Postgres connection string) |
| `vercel.json` | Vercel deployment config for the dashboard API |
| `real_flood_sample.jpg` | Real public-domain Katrina flooding photo (NIST #15001) |

### `api/` â€” Vercel serverless entry

| File | Purpose |
|------|---------|
| `api/index.py` | Re-exports the dashboard app for Vercel's Python runtime |
| `api/requirements.txt` | Minimal serverless dependencies (no torch) |

### `dashboard/` â€” Web dashboard for training history + sample intake

| File | Purpose |
|------|---------|
| `dashboard_server.py` | FastAPI app: lists training runs, per-epoch history, best-F1 stats, dataset stats, accepts new image uploads, runs live inference |
| `inference.py` | Shared inference + overlay rendering for dashboard and batch processing |
| `process_samples.py` | Processes 'pending' samples that couldn't be inferred live |
| `static/` | Frontend HTML/CSS/JS for the dashboard UI |

### `db/` â€” Postgres (Neon) logging and schema

| File | Purpose |
|------|---------|
| `db_logger.py` | `DBLogger` â€” optional Postgres logging for `train.py` (best-effort, never crashes training) |
| `init_db.py` | Creates Postgres tables from `schema.sql` |
| `schema.sql` | SQL: `training_runs`, `epoch_logs`, `samples`, `dataset_tiles` tables |
| `migrate_csv_logs.py` | Backfills existing `training_log_*.csv` files into Postgres |
| `sync_dataset_tiles.py` | Syncs local `index.json` dataset stats into Postgres |

### `docs/` â€” Documentation

| File | Purpose |
|------|---------|
| `INSTALL.md` | Step-by-step setup |
| `USER_GUIDE.md` | Day-to-day usage, CLI flags, FAQ |
| `MANUAL.md` | Full technical log â€” every experiment, bug found and fixed, exact numbers |
| `PROJECT_HISTORY.md` | Narrative of what was built and every approach tried |
| `DEPLOYMENT.md` | Running anywhere/in the cloud (Docker, cloud platforms) |
| `VERCEL_DEPLOYMENT.md` | Vercel-specific deployment |
| `DEVELOPMENT_PROVENANCE.md` | Development provenance tracking |
| `EXTERNAL_DATA_PLAN.md` | Plan for external data sources |
| `RESEARCH_NOTES.md` | Research notes on loss functions, augmentation |
| `NON_TECHNICAL_GUIDE.md` | Plain-English setup/run/maintain/troubleshoot/update guide |
| `RESOURCES.md` | Training data, samples, demos, model brief |
| `PACKAGE_AND_FILE_REFERENCE.md` | Every package and file explained |

### `notebooks/`

| File | Purpose |
|------|---------|
| `train_on_colab.ipynb` | Colab notebook for training on Google Colab (GPU) |

### `tests/` â€” 120 tests, all passing

| File | What it tests |
|------|---------------|
| `test_alerts.py` | **NEW** â€” flood scoring, severity bands, warning messages, env thresholds |
| `test_baseline.py` | SN8Baseline forward pass, batch size >1, gradient flow |
| `test_dataset.py` | Synthetic dataset, SpaceNet-8 loader, split stability, copy-paste, mosaic |
| `test_fix_index_pixel_counts.py` | Data-quality migration correctness |
| `test_losses.py` | Tversky, unified focal, RMI, TopK losses â€” bounds, gradients, edge cases |
| `test_metrics.py` | Per-class F1, ConfusionAccumulator |
| `test_model.py` | GeoFormer forward pass, gradients, grid-attention ablation, pretrained backbone, separate flood head |
| `test_postprocess.py` | Road-gap bridging, isolated flood suppression |
| `test_prepare_real_data.py` | Polygon rasterization, flooded marking |
| `test_train.py` | Checkpoint metrics, EMA, flood head reinit, patience step |

### `sample_outputs/` â€” Reference figures and logs

Training curves, demo outputs, mask sanity checks, and training CSVs from completed runs.

---

## Package reference â€” every dependency

| Package | What it does in this project |
|---------|------------------------------|
| `torch>=2.0` | PyTorch deep learning framework â€” builds and trains the neural network |
| `numpy` | Array math for images, masks, flood percentages, post-processing |
| `scipy` | Connected-component analysis in `postprocess.py` |
| `scikit-image` | `skeletonize()` for Phase 4 road-gap bridging |
| `matplotlib` | Plots demo figures, training curves, API overlay visualizations |
| `pillow` | Image I/O, resizing, GeoJSON polygon drawing in `prepare_real_data.py` |
| `fastapi` | Web API framework for `serve.py` |
| `uvicorn[standard]` | ASGI web server that runs `serve.py` |
| `python-multipart` | Form parsing for file uploads to `/predict` |
| `pytest` | Test framework for the 120-test suite |
| `psycopg2-binary` | PostgreSQL driver for dashboard/logging |
| `timm` | Optional â€” ImageNet-pretrained backbones (e.g. `efficientnet_b0`) |

The alerting system (`alerts.py`) uses only the Python standard library â€” no new packages required.

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|-------------|-----|
| `python: command not found` | Python not on your path | Use `python3` instead, or activate your virtual environment |
| `ModuleNotFoundError: No module named 'torch'` | Packages not installed | Run `pip install -r requirements.txt` inside the venv |
| `python -m pytest tests/` fails | A test is failing | Read the error message; check `docs/MANUAL.md` Â§9 for known issues |
| Training silently stops (no error) | Out of memory | Lower `--batch-size` or `--image-size` (see `docs/INSTALL.md` Â§7) |
| API won't start / port in use | Port 8000 taken | Use a different port: `uvicorn serve:app --port 8001` |
| "No checkpoint at checkpoints/best.pt" | Model not trained yet | Run `python train.py` first, or use random weights (predictions not meaningful) |
| PowerShell blocks activation script | Script execution disabled | `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Docker build fails | Missing files in image | Ensure all required `.py` files are present before building |

---

## How to update to a newer version

### If you cloned with Git (recommended)

```bash
git stash              # save any local changes
git pull origin main   # download the latest version
git stash pop          # restore your changes (resolve conflicts if any)
pip install -r requirements.txt  # get any new packages
python -m pytest tests/ -v       # verify
```

### If you only need a new model checkpoint (`best.pt`)

1. Download the new `checkpoints/best.pt`
2. Replace your local `checkpoints/best.pt`
3. Restart the API or re-run `demo.py` â€” it automatically uses the new checkpoint

### If you downloaded a ZIP

1. Download the new ZIP from GitHub
2. Extract to a new folder
3. Copy your `checkpoints/`, `.env`, and custom data into it
4. Delete the old folder, re-create the venv, `pip install -r requirements.txt`

### To be notified of new versions

Watch the GitHub repository (**Watch â†’ Releases only**) so you get emails when a new release is published.

---

## Resources: training data, samples, demos

See `docs/RESOURCES.md` for the full guide. Quick summary:

**Training data:**
- **SpaceNet-8** (free, public S3 bucket, no AWS account): `python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset`
- **Your own photos:** before/after pairs + hand-drawn masks + `index.json` (see `docs/MANUAL.md`)
- **Public-domain sample:** `real_flood_sample.jpg` (Katrina flooding, NIST #15001) â€” included in the repo

**Demo samples (already in repo):**
- `demo.py` â†’ `demo_output.png` â€” synthetic tile, 6-panel explanation figure
- `real_image_demo.py` â†’ `real_image_demo_output.png` â€” real photograph robustness check
- `sample_outputs/` â€” reference training curves, demo outputs, logs

**Documentation:**
- `README.md` â€” this file (overview + quickstart)
- `docs/INSTALL.md` â€” setup
- `docs/USER_GUIDE.md` â€” day-to-day commands
- `docs/MANUAL.md` â€” full technical log and honest findings
- `docs/NON_TECHNICAL_GUIDE.md` â€” plain-English guide for non-programmers
- `docs/PACKAGE_AND_FILE_REFERENCE.md` â€” every package and file explained

---

## FAQ

**Q: Do I need a powerful computer?**
A: For demos and the API, any modern computer works. For training on real data, 8â€“16 GB RAM is recommended and a GPU makes it much faster.

**Q: Can I use this during an actual flood emergency?**
A: Not yet. This is a research prototype. It has not been validated on enough real flood data to be trusted for life-safety decisions.

**Q: Do I need an AWS account to download real data?**
A: No. The SpaceNet-8 bucket used by `prepare_real_data.py` is publicly accessible without credentials.

**Q: What does "best.pt" mean?**
A: It's the checkpoint file the training run decided was "best" based on its loss number. "Best" means lowest loss during training â€” it does not mean the model is perfect or ready for real use.

**Q: How do I get flood warnings?**
A: Run `demo.py` or `uvicorn serve:app --port 8000`. Warnings appear when the flooded percentage crosses the threshold (default 5%). Configure alerts via environment variables (see `alerts.py`).

---

## Citation

If you use this work, please cite the thesis:

> Dual-Axis GeoFormer: Exploiting Global-Local Dependencies for Multiclass Flood Segmentation of Narrow Infrastructure via MaxViT.

Repository: https://github.com/Redwan002117/D_A_GeoFormer## Flood Detection & Geospatial Scope

This repository is being aligned to the flood-impact workflow described in [docs/FLOOD_DETECTION_SPEC.md](docs/FLOOD_DETECTION_SPEC.md).

Current implemented detection classes (model/checkpoint/dashboard):
- ackground
- uilding
- oad
- looded

Current dashboard capability:
- Select a local reference terrain tile (SpaceNet-8 index) or upload a pre/post pair.
- Optionally compare a reference pre-event image against a newly uploaded current-condition image.
- Run live inference with the selected checkpoint and store the result as a sample record.

Planned extensions to fully match the spec:
- Agricultural field / cropland segmentation class.
- Permanent-water vs floodwater separation.
- Georeferenced vector export (GeoJSON/GeoTIFF) and before/after impact statistics.
