# Google Colab CLI setup (for this repo)

This project’s training runs on a GPU machine (not Vercel). The [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) can provision a Colab runtime from the terminal, run training, and pull back checkpoints/logs.

> Platform note: Google Colab CLI currently supports **Linux and macOS** only (not Windows). On Windows, run these commands from WSL, or use the Colab notebook flow in `docs/TRAINING_COMPUTE.md`.

## Install

```bash
# recommended
uv tool install google-colab-cli

# or
pip install google-colab-cli
```

## Authenticate

```bash
# OAuth (default)
colab login

# or ADC
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

## Run training on a Colab GPU runtime

From the repo root:

```bash
# 1) Provision a GPU runtime
colab new -s geoformer --gpu T4

# 2) Upload project files (or clone the repo inside the runtime)
colab upload -s geoformer . /content/D_A_GeoFormer

# 3) Install deps and run the one-command worker
colab exec -s geoformer -f - <<'PY'
import os, subprocess, sys
os.chdir('/content/D_A_GeoFormer')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-e', '.[train]'])
subprocess.check_call(['geoformer', 'up', '--preset', 'gpu'])
PY

# 4) Download artifacts
colab download -s geoformer /content/D_A_GeoFormer/checkpoints/best.pt ./checkpoints/best.pt
colab download -s geoformer /content/D_A_GeoFormer/training_log.csv ./training_log.csv

# 5) Release the VM
colab stop -s geoformer
```

## Ephemeral run (auto-cleanup)

For a script-based run:

```bash
colab run --gpu T4 scripts/train_colab.sh
```

(Use `--keep` while debugging so the VM stays alive for logs/checkpoints.)

## What to sync back

After training, sync artifacts/results to Neon + Blob so the dashboard shows them:

```bash
geoformer up --preset gpu
# or separately
python scripts/upload_artifacts.py --run-name <run_name> --checkpoint checkpoints/best.pt --csv training_log.csv
```

Set `DATABASE_URL` and `BLOB_READ_WRITE_TOKEN` in the runtime environment before syncing.
