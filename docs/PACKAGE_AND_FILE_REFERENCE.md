# Package & File Reference

A complete reference for every package and every file in the Dual-Axis GeoFormer codebase, with its purpose and why it is used.

---

## Part 1 — Packages (requirements.txt)

| Line | Package | What it is | What it does in this project |
|------|---------|-----------|------------------------------|
| 1 | `torch>=2.0` | PyTorch — the deep learning framework | Builds and trains the neural network (encoder, decoder, attention modules, loss functions). Runs on CPU or CUDA automatically. |
| 2 | `numpy` | Numerical computing | Array math for images, masks, flood percentages, and post-processing (skeletonizing, gap bridging). |
| 3 | `scipy` | Scientific computing | Image labeling/connected-component analysis in `postprocess.py` (suppress isolated flood blobs). |
| 4 | `scikit-image` | Image processing | `skeletonize()` for Phase 4 road-gap bridging in `postprocess.py`. |
| 5 | `matplotlib` | Plotting | Draws demo figures (`demo_output.png`, `real_image_demo_output.png`), training curves (`plot_training_curve.py`), and API overlay visualizations. |
| 6 | `pillow` | Image I/O (PIL fork) | Loads/saves PNG/JPG/TIFF images, resizes tiles, draws GeoJSON polygons to masks in `prepare_real_data.py`. |
| 7 | `fastapi` | Web API framework | Powers `serve.py` (deployable inference API with `/health` and `/predict` endpoints). |
| 8 | `uvicorn[standard]` | ASGI web server | Runs `serve.py` locally (`uvicorn serve:app --port 8000`). |
| 9 | `python-multipart` | Form parsing | Lets `/predict` accept file uploads (`pre` and `post` images as multipart form fields). |
| 10 | `pytest` | Test framework | Runs the test suite in `tests/` that validates the model, losses, dataset, post-processing, training, etc. |
| 11 | `psycopg2-binary` | PostgreSQL driver | Writes training logs to Neon Postgres (`db/db_logger.py`) so the dashboard can chart run history. |
| 12 | `timm` | PyTorch image models | Optional — provides ImageNet-pretrained backbones (e.g. `efficientnet_b0`) when `--pretrained-backbone` is used. Not needed for the default from-scratch run. |

### New packages for the alerting system

None — the alerting system (`alerts.py`) uses only Python standard library (`json`, `urllib`, `smtplib`, `email`, `pathlib`) plus `requests` if you want webhook delivery with retries. `requests` is optional; `urllib` from the standard library is used by default so no extra install is needed. If you want to add `requests` for simpler webhook code, add it to `requirements.txt`.

---

## Part 2 — Files (root level)

| File | Purpose | Why it exists |
|------|---------|---------------|
| **`model.py`** | The core architecture: `DualAxisGeoFormer` — Siamese MaxViT-style encoder, DiffModule, U-decoder, Geo-Head. Defines `GeoFormerConfig`. Now also includes `compute_flood_score()` for automatic flood detection. | This is the thesis's proposed model. It takes pre + post flood tiles and outputs a 4-class flood segmentation map plus a grid-attention saliency map. |
| **`train.py`** | Training loop: dataloaders, loss computation, checkpointing (best/last/epoch_N), EMA, resume, flood-head patience, ConfusionAccumulator metrics. | Trains the model on synthetic or real SpaceNet-8 data. Contains all the knobs (learning rate, class weights, oversampling, separate flood head, etc.). |
| **`evaluate.py`** | Loads a checkpoint and prints per-class F1, coverage, and mean loss on synthetic or real data. | Lets you check how good a trained model actually is, including a "COLLAPSED" flag when a class is present in ground truth but never predicted. |
| **`demo.py`** | End-to-end demo: runs the model on a synthetic pre/post tile pair, saves `demo_output.png` with 6 panels (input, output, saliency, Phase 4 bridging). Now prints flood warnings. | Proves the pipeline runs end-to-end. Uses random weights if no checkpoint exists. |
| **`real_image_demo.py`** | Runs the model on a real photograph (Katrina flooding, NIST image) paired with a generated dry stand-in. | Robustness check — verifies the architecture doesn't crash on real texture/shadows. Explicitly labeled exploratory, not an accuracy claim. |
| **`serve.py`** | FastAPI inference API: `GET /health`, `POST /predict` (returns class fractions + base64 PNG overlay). Now includes flood detection and warning fields. | Makes the model deployable anywhere a container runs. |
| **`alerts.py`** | **New.** Alerting module: sends flood warnings via webhook (HTTP POST), SMTP email, or log-file append. Configurable via environment variables. | Lets operators receive automatic warnings when the model detects flooding above a threshold. |
| **`dataset.py`** | `SyntheticFloodDataset` (built-in, no download) and `SpaceNet8Dataset` (real data loader with augmentation, copy-paste, mosaic). | Feeds images and masks into training. Synthetic is for pipeline validation; SpaceNet-8 is for real benchmark training. |
| **`losses.py`** | `TverskyLoss`, `AsymmetricUnifiedFocalLoss`, `RegionMutualInformationLoss`, `TopKLoss`. | Loss functions for training. Tversky weights missed floods more than false alarms (thesis Phase 3). The others are experimental alternatives for the rare flood class. |
| **`postprocess.py`** | Phase 4: `bridge_road_gaps` (attention-guided road reconnection) and `suppress_isolated_flood_predictions` (removes tiny false flood blobs). | Post-processing that runs after the model predicts. Makes road predictions more connected and flood predictions less noisy. |
| **`prepare_real_data.py`** | Downloads real SpaceNet-8 tiles from a public S3 bucket (no AWS credentials), rasterizes GeoJSON labels into class-index masks. | Gets you real labeled flood data for training without needing an AWS account. |
| **`baseline.py`** | `SN8Baseline` — a U-Net with ResNet-34 encoder, no bi-temporal fusion, no attention. | Comparison point for Table 2 in the thesis. Shows what the proposed GeoFormer improves over. |
| **`checkpoint_utils.py`** | `load_checkpoint_model()` — loads a checkpoint into the right model class (GeoFormer or baseline), prefers EMA weights. | Shared logic used by `demo.py`, `evaluate.py`, `serve.py`, and the dashboard so checkpoint loading is consistent. |
| **`fix_index_pixel_counts.py`** | One-time migration that recomputes `class_pixel_counts` from actual saved mask PNGs (fixes stale 1300×1300 resolution metadata). | Fixes a data-quality bug where oversampling weights were based on wrong pixel counts. |
| **`plot_training_curve.py`** | Reads `training_log.csv` and plots train/val loss and per-class F1 curves. | Visualizes how training progressed — loss going down, F1 going up. |
| **`audit_data_quality.py`** | Data-quality audit tool. | Finds mismatches between stored metadata and actual data files. |
| **`requirements.txt`** | Python dependencies (see Part 1 above). | Tells `pip install -r requirements.txt` what to install. |
| **`Dockerfile`** | Container definition for the inference server. | Lets you deploy `serve.py` as a Docker image on any cloud. |
| **`.dockerignore`** | Files to exclude from the Docker build. | Keeps the image small (excludes docs, images, CSVs, caches). |
| **`.env.example`** | Template for `DATABASE_URL` (Neon Postgres connection string). | Copy to `.env` if you want Postgres logging + dashboard. Optional. |
| **`vercel.json`** | Vercel deployment config. | Deploys the dashboard's API read-only half to Vercel serverless. |
| **`real_flood_sample.jpg`** | Real public-domain Katrina flooding photo (NIST #15001). | Used by `real_image_demo.py` as a robustness-check input. |

---

## Part 3 — Files by folder

### `api/` — Vercel serverless entry

| File | Purpose |
|------|---------|
| `api/index.py` | Re-exports the dashboard app so Vercel's Python runtime can serve it. Single source of truth is `dashboard/dashboard_server.py`. |
| `api/requirements.txt` | Minimal dependencies for the serverless deployment (fastapi, psycopg2-binary, python-multipart — no torch). |

### `dashboard/` — Web dashboard for training history + sample intake

| File | Purpose |
|------|---------|
| `dashboard_server.py` | FastAPI app: lists training runs, per-epoch history, best-F1 stats, dataset stats, accepts new pre/post image uploads, runs live inference. |
| `inference.py` | Shared inference + overlay rendering used by both the dashboard (live on upload) and `process_samples.py` (batch backfill). |
| `process_samples.py` | Processes 'pending' samples that couldn't be inferred live (e.g. no checkpoint yet). Retries them once a checkpoint exists. |
| `__init__.py` | Empty package marker. |
| `static/` | Frontend HTML/CSS/JS for the dashboard UI. |

### `db/` — Postgres (Neon) logging and schema

| File | Purpose |
|------|---------|
| `db_logger.py` | `DBLogger` — optional Postgres logging for `train.py`. Best-effort: never crashes training if the DB is unreachable. |
| `init_db.py` | One-time: creates the Postgres tables from `schema.sql`. |
| `schema.sql` | SQL schema: `training_runs`, `epoch_logs`, `samples`, `dataset_tiles` tables. |
| `migrate_csv_logs.py` | One-time backfill: loads existing `training_log_*.csv` files into Postgres. |
| `sync_dataset_tiles.py` | Syncs local `index.json` dataset stats into Postgres so the dashboard can serve them without local disk access. |

### `docs/` — Documentation

| File | Purpose |
|------|---------|
| `INSTALL.md` | Step-by-step setup (venv, pip install, verify, memory limits). |
| `USER_GUIDE.md` | Day-to-day usage, CLI flags, FAQ. |
| `MANUAL.md` | Full technical log — every experiment, bug found and fixed, exact numbers. |
| `PROJECT_HISTORY.md` | Narrative of what was built and every approach tried. |
| `DEPLOYMENT.md` | Running anywhere/in the cloud (Docker, cloud platforms). |
| `VERCEL_DEPPLOYMENT.md` | Vercel-specific deployment. |
| `DEVELOPMENT_PROVENANCE.md` | Development provenance tracking. |
| `EXTERNAL_DATA_PLAN.md` | Plan for external data sources. |
| `RESEARCH_NOTES.md` | Research notes on loss functions, augmentation, etc. |
| `NON_TECHNICAL_GUIDE.md` | Plain-English setup, run, maintain, troubleshoot, update steps. |
| `RESOURCES.md` | Where to find training data, samples, demos, and model brief. |
| `PACKAGE_AND_FILE_REFERENCE.md` | Every package and file explained (this file). |

### `notebooks/`

| File | Purpose |
|------|---------|
| `train_on_colab.ipynb` | Colab notebook for training on Google Colab (GPU). |

### `tests/` — Test suite

| File | What it tests |
|------|---------------|
| `test_baseline.py` | SN8Baseline forward pass, batch size >1, gradient flow. |
| `test_dataset.py` | Synthetic dataset shapes, reproducibility, SpaceNet-8 missing-dir failure, split stability, copy-paste, mosaic, tile grid parsing. |
| `test_fix_index_pixel_counts.py` | The data-quality migration correctness. |
| `test_losses.py` | Tversky, unified focal, RMI, TopK losses — bounds, gradients, edge cases. |
| `test_metrics.py` | Per-class F1, ConfusionAccumulator (doesn't mask class collapse). |
| `test_model.py` | GeoFormer forward pass, batch >1, gradients, grid-attention ablation, saliency batch dimension, pretrained backbone wiring, freeze/unfreeze, separate flood head. |
| `test_postprocess.py` | Road-gap bridging, isolated flood suppression, edge cases. |
| `test_prepare_real_data.py` | Polygon rasterization, flooded marking, holes. |
| `test_train.py` | Checkpoint metrics (val_loss/mean_f1/min_f1), EMA, flood head reinit, patience step. |
| `test_alerts.py` | **New.** Flood score computation, warning thresholds, severity levels, alert dispatch (webhook/email/log). |

### `sample_outputs/` — Reference figures and logs

Training curves (`training_curve.png`, `training_curve_real.png`, etc.), demo outputs (`demo_output.png`, `real_image_demo_output.png`), mask sanity checks, and training CSVs from completed runs.

---

## Part 4 — How auto-update works (for operators)

There is no built-in auto-updater yet. To update to a newer version of the software:

**If you cloned with Git (recommended):**
```bash
git stash          # save local changes
git pull origin main   # get latest version
git stash pop      # restore your changes
pip install -r requirements.txt   # get any new packages
python -m pytest tests/ -v        # verify
```

**If you only need a new model checkpoint (`best.pt`):**
Download the new file and replace `checkpoints/best.pt`. Restart the API or re-run `demo.py`.

**To be notified of new versions:** Watch the GitHub repository (click "Watch" → "Releases only") so you get emails when a new release is published.