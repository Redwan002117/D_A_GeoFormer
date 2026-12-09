# GPU Training Guide (Connect a GPU to GeoFormer)

This guide explains how to **connect/use a GPU** to train the Dual-Axis GeoFormer model and have results appear in the live dashboard.

## Important (Vercel limitation)

The live Vercel dashboard **cannot run full training**. It is serving-only (FastAPI + Neon + Blob) and does not include PyTorch/CUDA or long-running GPU compute.

**"Connect a GPU" means:** run the GeoFormer training worker on a machine that has a GPU (local PC, Colab, or a rented GPU VM), then sync metrics/artifacts to the same Neon DB / Blob store used by the dashboard.

---

## What you need

- An NVIDIA GPU with a working driver (local/VM), **or** a Colab/Kaggle GPU runtime.
- Python 3.10+ (3.12 recommended).
- This repo's code.
- A dataset (SpaceNet-8 prepared by `prepare_real_data.py` / `geoformer data`).
- Optional but recommended for dashboard sync:
  - `DATABASE_URL` (Neon Postgres)
  - `BLOB_READ_WRITE_TOKEN` (Vercel Blob)

---

## Option A ? Local NVIDIA GPU (Windows / Linux)

### 1) Confirm the GPU is visible

**Windows (PowerShell):**
```powershell
nvidia-smi
```

**Linux:**
```bash
nvidia-smi
```

You should see your GPU name, driver version, and CUDA version.

### 2) Clone and bootstrap the project

**Windows (PowerShell):**
```powershell
git clone https://github.com/NotEmoliaN/D_A_GeoFormer.git
cd D_A_GeoFormer
.\scripts\bootstrap.ps1
```

**Linux/macOS:**
```bash
git clone https://github.com/NotEmoliaN/D_A_GeoFormer.git
cd D_A_GeoFormer
./scripts/bootstrap.sh
```

The bootstrap creates `.venv`, installs dependencies, installs the `geoformer` CLI, and runs a doctor check.

### 3) Install a CUDA-enabled PyTorch build (if needed)

Check whether PyTorch sees CUDA:
```bash
# Windows
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('cuda_available=', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"

# Linux/macOS
./.venv/bin/python -c "import torch; print(torch.__version__); print('cuda_available=', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-gpu')"
```

If `cuda_available= False`, install the correct CUDA wheel for your system (pick the CUDA version matching your driver; example uses CUDA 12.1):

```bash
# Windows
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

# Linux
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio
```

For other CUDA versions, use the official PyTorch selector: https://pytorch.org/get-started/locally/

Re-run the CUDA check. You want `cuda_available= True`.

### 4) Configure dashboard sync (.env)

Create/edit `.env` in the repo root (do not commit it):

```env
DATABASE_URL=postgresql://...neon.../neondb?sslmode=require
BLOB_READ_WRITE_TOKEN=vercel_blob_rw_...
```

Notes:
- `DATABASE_URL` makes training runs/epochs appear in the dashboard.
- `BLOB_READ_WRITE_TOKEN` uploads checkpoints/logs/plots to Vercel Blob.
- If these are missing, training can still run locally, but the live dashboard won?t receive the new run/artifacts.
- Keep `.env.local` limited to Blob/Vercel local tokens; `.env` should own `DATABASE_URL` (see existing repo notes).

### 5) Prepare data

```bash
# recommended full dataset
geoformer data

# or smaller local subset
geoformer data --max-images 200

# or directly
python prepare_real_data.py
```

The GPU preset expects `real_sn8_dataset_full` by default (see `geoformer` preset config).

### 6) Run training on GPU

**Recommended (one command):**
```bash
# Windows
.\.venv\Scripts\geoformer.cmd up --preset gpu

# Linux/macOS
geoformer up --preset gpu
```

This runs: doctor checks ? data prep/check ? training ? sample processing/sync flow (preset-dependent).

**Train only (GPU preset):**
```bash
geoformer train --preset gpu
```

**Manual GPU command (equivalent style):**
```bash
python train.py --data-dir real_sn8_dataset_full --image-size 256 --batch-size 16 --grad-accum 2 --amp --epochs 200 --lr 5e-4 --tversky-alpha 0.15 --tversky-beta 0.85 --oversample-rare-classes --class-weights "1,2,2,4" --checkpoint-metric min_f1 --augment --freeze-backbone-epochs 3 --separate-flood-head --pretrained-backbone efficientnet_b0 --upload-artifacts
```

### 7) Verify GPU is actually used

When training starts, you should see:
- `Device: cuda`
- `AMP: fp16 mixed precision ON (CUDA)` (GPU preset uses `--amp`)

In another terminal:
```bash
nvidia-smi
```
You should see a Python process using GPU memory/utilization.

You can also run:
```bash
geoformer doctor --online
```

### 8) Confirm dashboard received the run

Open the dashboard (local or Vercel) and check:
- Training tab shows the new run/epochs
- Overview metrics update
- Artifacts tab shows uploaded checkpoint/log/plot (when uploads enabled)

If you trained without DB/Blob configured, run sync manually after setting env vars:
```bash
python db/sync_artifacts.py --run-name <run_name> --checkpoint checkpoints/best.pt --csv training_log.csv
```

---

## Option B ? Google Colab GPU (no local GPU)

This is the easiest way to "connect" a GPU if your laptop has no NVIDIA GPU.

### 1) Open Colab and enable GPU
In Colab: **Runtime ? Change runtime type ? T4 GPU** (or available GPU).

### 2) Run the project
Use the existing notebook:
- `notebooks/train_on_colab.ipynb`

Or use the terminal/bootstrap flow inside Colab:
```bash
!git clone https://github.com/NotEmoliaN/D_A_GeoFormer.git
%cd D_A_GeoFormer
!./scripts/bootstrap.sh
```

Set env vars in Colab (before training/sync):
```python
import os
os.environ["DATABASE_URL"] = "postgresql://..."
os.environ["BLOB_READ_WRITE_TOKEN"] = "vercel_blob_rw_..."
```

Then run:
```bash
!geoformer up --preset gpu
```

### 3) Colab CLI (terminal-driven)
You can also provision/run via Google Colab CLI from a supported machine (Linux/macOS). See:
- `docs/COLAB_CLI.md`

This is useful when you want terminal-driven GPU runs that sync back to the same dashboard.

---

## Option C ? Remote GPU VM (RunPod / Vast.ai / Lambda / SSH server)

Use this when you want a persistent or faster rented GPU.

### 1) Rent/provision a GPU VM
Pick a machine with an NVIDIA GPU (T4/L4/A10/A100 etc.), CUDA drivers, and enough disk.

### 2) SSH into the VM and set up
```bash
git clone https://github.com/NotEmoliaN/D_A_GeoFormer.git
cd D_A_GeoFormer
./scripts/bootstrap.sh
```

### 3) Install/check CUDA PyTorch
Same as Option A step 3. On many GPU images PyTorch is preinstalled; still verify with `torch.cuda.is_available()`.

### 4) Add `.env` (same dashboard DB/Blob)
```env
DATABASE_URL=postgresql://...
BLOB_READ_WRITE_TOKEN=vercel_blob_rw_...
```

### 5) Train
```bash
geoformer up --preset gpu
```

### 6) (Optional) Keep sample processing running
If you want dashboard-uploaded samples to be processed continuously on this GPU machine:
```bash
geoformer watch
```

---

## Option D ? Connect the dashboard "Start training" button to a GPU worker

The dashboard button is already wired, but **Vercel still does not train**. It can dispatch to an external worker.

### 1) Configure Vercel env vars
In the Vercel project settings (Production/Preview as needed):
- `TRAINING_DISPATCH_WEBHOOK_URL` = your trusted worker endpoint
- `TRAINING_DISPATCH_TOKEN` = optional bearer token sent by dashboard

### 2) What the dashboard sends
`POST /api/training/dispatch` forwards JSON like:
```json
{
  "source": "geoformer-dashboard",
  "preset": "gpu",
  "note": "optional note",
  "requested_at": "2026-...",
  "repo": "NotEmoliaN/D_A_GeoFormer"
}
```

### 3) What your worker should do
Your webhook/worker should validate the request/token, then start a GPU job that runs:

```bash
geoformer up --preset gpu
```

(or the selected preset).

That worker is where the GPU is actually "connected".

### 4) Expected result
- Dashboard shows dispatch status.
- Worker runs training on GPU.
- Worker syncs logs/artifacts to Neon/Blob.
- Dashboard Training/Overview tabs update with the new run.

---

## Presets (what they mean)

- `gpu` ? real training preset (256px, AMP, effective batch 32, full dataset path defaults)
- `local` ? small CPU/local debugging preset
- `smoke` ? synthetic 1-epoch pipeline check (no DB/uploads)

Use `gpu` for actual GPU training.

---

## Common problems

### "CUDA not available" / training uses CPU
- NVIDIA driver not installed or not visible (`nvidia-smi` fails).
- PyTorch CPU wheel installed instead of CUDA wheel.
- Running inside a VM/container without GPU passthrough.
- On Colab, runtime type is not set to GPU.

Fix: install correct CUDA PyTorch build and verify with `torch.cuda.is_available()`.

### Out of GPU memory (OOM)
Try smaller settings:
```bash
python train.py --data-dir real_sn8_dataset_full --image-size 256 --batch-size 8 --grad-accum 4 --amp ...
```
Or reduce `--image-size` to `128`, or use the `local` preset for debugging.

### Training runs but dashboard doesn?t update
- `DATABASE_URL` missing/incorrect on the training machine.
- `BLOB_READ_WRITE_TOKEN` missing (artifacts won?t upload).
- `--preset smoke` was used (smoke mode skips DB/uploads).
- Running on Vercel (not supported for training).

### Dashboard "Start training" says manual mode
`TRAINING_DISPATCH_WEBHOOK_URL` is not configured. This is expected; run the shown command on a GPU machine or configure a worker webhook.

---

## Quick checklist

- [ ] `nvidia-smi` shows GPU
- [ ] `torch.cuda.is_available()` is `True`
- [ ] `.env` has `DATABASE_URL` and `BLOB_READ_WRITE_TOKEN`
- [ ] dataset prepared (`real_sn8_dataset_full` for GPU preset)
- [ ] `geoformer up --preset gpu` starts on the GPU machine
- [ ] training log shows `Device: cuda`
- [ ] dashboard shows new run/epochs/artifacts
