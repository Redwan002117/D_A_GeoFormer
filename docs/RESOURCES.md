# Dual-Axis GeoFormer — Resources Guide

Where to find training data, sample files, demos, and documentation to understand the model.

---

## A. Training data (where to get real flood imagery)

### 1. SpaceNet-8 (recommended real dataset)
**What:** Real aerial/satellite before/after tiles from the 2021 Germany flood and Louisiana-East AOIs, with labeled buildings, roads, and flooded areas.

**Cost:** Free — public S3 bucket, **no AWS account or credentials needed**.

**How to download:**
```bash
python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset
```
- `--n-tiles` = how many tiles per AOI (start with 24, go up to 100–300 for serious training)
- `--aoi` = which area: `Germany_Training_Public`, `Louisiana-East_Training_Public`, or `all`
- `--append` = add to an existing dataset instead of overwriting

This produces a folder (`real_sn8_dataset/`) with `pre/`, `post/`, `mask/` subfolders and an `index.json`. Point training at it:
```bash
python train.py --data-dir real_sn8_dataset --image-size 256 --epochs 60 --batch-size 2
```

**Honest note:** This project's own experiments show small real-data samples are not enough to reliably detect flooded buildings and roads. More tiles + more compute time = better results.

### 2. Your own flood photos
You can train on your own before/after photo pairs if you have them. You need:
- A "before" image and a matching "after" image of the same location
- A hand-drawn mask image labeling each pixel as background/building/road/flooded
- An `index.json` file listing all three paths per tile

See `docs/MANUAL.md` "Preparing real SpaceNet-8 data" for the exact folder layout.

### 3. Public-domain sample (already included)
`real_flood_sample.jpg` — a genuine NIST aerial photo of Hurricane Katrina flooding in New Orleans. Used by `real_image_demo.py` as a robustness check (exploratory only, not an accuracy claim).

---

## B. Demo samples (already in the repository)

| File | What it does |
|------|-------------|
| `demo.py` | Runs the model on a synthetic before/after tile pair and saves `demo_output.png` with 6 explanation panels. Quickest way to see the pipeline in action. |
| `real_image_demo.py` | Runs the model on the real Katrina photo (`real_flood_sample.jpg`). Robustness check — verifies the model runs on real photographs without crashing. |
| `sample_outputs/demo_output.png` | Reference output from `demo.py`. |
| `sample_outputs/real_image_demo_output.png` | Reference output from `real_image_demo.py`. |
| `sample_outputs/training_curve.png` | Example loss + F1 curves from a completed training run. |
| `sample_outputs/training_log.csv` | Example training log (per-epoch loss and F1 numbers). |

Run `python demo.py` to generate your own `demo_output.png`.

---

## C. Documentation to understand the model

| Document | Best for |
|----------|----------|
| `README.md` | One-page overview. Start here. Includes an honest "what's real vs. simplified" table. |
| `docs/INSTALL.md` | Getting the software running on your computer. |
| `docs/USER_GUIDE.md` | Day-to-day commands, training flags, FAQ. |
| `docs/MANUAL.md` | Full technical log — every experiment, every bug found and fixed, exact numbers. The "honest findings" section is essential reading before presenting results. |
| `docs/PROJECT_HISTORY.md` | Narrative of what was built and every approach tried. |
| `docs/DEPLOYMENT.md` | Running the API in the cloud or via Docker. |
| `docs/VERCEL_DEPLOYMENT.md` | Deploying the dashboard to Vercel. |
| `docs/RESEARCH_NOTES.md` | Notes on loss functions, augmentation strategies, and experimental results. |
| `docs/NON_TECHNICAL_GUIDE.md` | Plain-English setup, run, maintain, and troubleshoot steps. |
| `docs/PACKAGE_AND_FILE_REFERENCE.md` | Every package and file explained. |

---

## D. Model brief (plain English)

**What it is:** A computer vision model that looks at two photos of the same place (before and after a flood) and marks which areas are underwater, which are buildings, which are roads, and which are ordinary ground.

**The core idea (simple):**
- The model looks at both photos at the same time using the same "eyes" (a shared encoder).
- It computes the difference between before and after.
- It turns those differences into a color-coded map.

**What makes it different:** It uses an attention mechanism that lets distant parts of an image "talk to each other" in a single step — so a flooded road on one side of the photo can be connected to a dry road on the other side, helping reconnect broken roads after flooding.

**What it outputs:**
- A color map: background / building / road / flooded
- Percentages of each class (e.g., "8% flooded")
- An attention map showing which parts of the image the model focused on
- An automatic flood warning when the flooded area crosses your threshold

**Current status:** Working pipeline, randomly initialized weights by default. Proven to run end-to-end. Not yet trained on enough real data to be a dependable flood detector.

---

## E. Quick commands cheat sheet

```bash
# 1. Setup (first time only)
git clone https://github.com/Redwan002117/D_A_GeoFormer.git
cd D_A_GeoFormer
python -m venv .venv
.venv\Scripts\Activate.ps1     # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt

# 2. Verify
python model.py
python -m pytest tests/ -v

# 3. Demo (with flood warning)
python demo.py

# 4. Real data
python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset

# 5. Train on real data
python train.py --data-dir real_sn8_dataset --image-size 256 --epochs 60 --batch-size 2

# 6. Evaluate
python evaluate.py --checkpoint checkpoints/best.pt --data-dir real_sn8_dataset

# 7. Run API (with flood warnings)
uvicorn serve:app --port 8000
```

---

## F. Where to get help

- Read `docs/MANUAL.md` — it documents every experiment and bug fix this project has encountered.
- Open an issue on GitHub: https://github.com/Redwan002117/D_A_GeoFormer/issues
- Include your operating system, the exact command you ran, and the full error message.