# Dual-Axis GeoFormer — Non-Technical User Guide

This guide is for anyone who wants to use the flood-detection tool without writing code. No programming experience is needed.

---

## 1. What this project does (in plain English)

Dual-Axis GeoFormer looks at **two pictures of the same place** — one taken before a flood, one taken after — and produces a color-coded map showing:

- **Background** (ordinary dry ground)
- **Buildings**
- **Roads**
- **Flooded areas** (where water has appeared)

It is designed for "narrow infrastructure" — roads, buildings, and other thin features that are easy to miss in flood imagery. The goal is to help answer: *Where did water show up, and what was under it?*

**How it works (simple version):**
1. You give it a "before" photo and an "after" photo.
2. The computer model compares them pixel by pixel.
3. It highlights what changed — especially where dry ground or roads became water.
4. You get back a visual map plus percentages (e.g. "12% of this area looks flooded").
5. If the flooded area crosses a warning threshold, the system can **auto-warn you** (see Section 10).

**Honest limitation:** The model included in this repository is a **working prototype**. It runs correctly and produces images, but it has not yet been trained on enough real flood data to be trusted for emergency decisions. Think of it as a proof that the idea works, not a finished product you should rely on in a real disaster.

---

## 2. What you need before you start

| Thing | Why | Notes |
|-------|-----|-------|
| A computer (Windows, Mac, or Linux) | To run the software | |
| Python 3.10 or newer | The software is written in Python | Python 3.14 tested |
| About 2 GB of free disk space | For the program and its support files | PyTorch alone is large (~1–2 GB) |
| 8 GB RAM (recommended) | Training uses a lot of memory | 4–6 GB works for small demo runs |
| Internet connection (one-time) | To download support files | Needed only during setup |
| (Optional) A graphics card (GPU) | Makes training faster | Not required — everything runs on regular processors |

---

## 3. Step-by-step setup

These commands are typed into a terminal (Command Prompt or PowerShell on Windows, Terminal on Mac/Linux).

### Step 1: Get the code

```bash
git clone https://github.com/Redwan002117/D_A_GeoFormer.git
cd D_A_GeoFormer
```

If you don't have `git`, download the ZIP from GitHub and extract it instead.

### Step 2: Create a separate workspace (virtual environment)

This keeps this project's files separate from anything else on your computer.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell says scripts are disabled, run PowerShell as Administrator once and type:
```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try again.

**Mac / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

You'll know it worked when your command prompt shows `(.venv)`.

### Step 3: Install the support files

```bash
pip install -r requirements.txt
```

This downloads everything the project needs (about 40 small support packages). It may take a few minutes.

### Step 4: Verify everything works

Run these four commands in order. Each should finish without errors:

```bash
python model.py
python losses.py
python postprocess.py
python -m pytest tests/ -v
```

You should see output like `logits: (1, 4, 256, 256)` and `107 passed`. If all four pass, your setup is good.

---

## 4. How to run a demo

```bash
python demo.py
```

This:
1. Builds the model (uses random starting weights if no trained file exists — that's normal on first run).
2. Generates a synthetic before/after scene (a road, some buildings, a flooded area).
3. Runs it through the model.
4. Saves a picture called `demo_output.png` showing every step.

Open `demo_output.png` to see the results. Panel 3 shows the model's prediction; Panel 6 shows a post-processing step that reconnects broken roads.

**If you have trained the model** (see Section 9), `demo.py` will use the trained file `checkpoints/best.pt` automatically and print what data it was trained on. It will also print a **flood warning** if the predicted flooded area crosses the warning threshold.

---

## 5. How to use the web API (no coding required)

The project includes a small web service you can run on your own computer. It lets you upload a before/after photo pair through a web address and get a prediction back — including an automatic flood warning if water is detected above the threshold.

### Start the service

```bash
uvicorn serve:app --port 8000
```

Leave this running. In another terminal window (or browser), visit:

```
http://localhost:8000/health
```

You should see a status message telling you what model is loaded.

### Send a before/after pair

Using `curl` (built into Windows 10/11, Mac, and Linux):

```bash
curl -F "pre=@before.jpg" -F "post=@after.jpg" http://localhost:8000/predict
```

Replace `before.jpg` and `after.jpg` with your actual photo filenames. The service returns JSON including:
- What percentage of each class it detected (background, building, road, flooded)
- Whether a flood was **detected** and the **warning level** (none / low / medium / high)
- A base64-encoded picture (the prediction map) — you can save this as a PNG to view it

**Example response:**
```json
{
  "class_pixel_fractions": {"flooded": 0.124, "building": 0.05, "road": 0.08, "background": 0.746},
  "flood_detected": true,
  "flood_percentage": 12.4,
  "severity": "medium",
  "warning": "FLOOD WARNING: 12.4% of the area shows flood evidence.",
  "overlay_png_base64": "..."
}
```

**Important:** Without a trained checkpoint (`checkpoints/best.pt`), the API runs with random starting weights and will not produce meaningful flood predictions. Train first (Section 9), or treat the API as a demonstration of the pipeline, not a real detector.

---

## 6. Color meanings in output images

The prediction maps use these colors:

| Color | Class | Meaning |
|-------|-------|---------|
| Light gray/white | Background | Ordinary dry ground, no special feature |
| Gray-green | Building | A building footprint |
| Dark teal | Road | A road or path |
| Blue | Flooded | An area the model thinks is under water |

---

## 7. Auto flood detection and warnings

The system can automatically detect flooding and warn you when the flooded area crosses a threshold you choose.

### How detection works

After the model compares your before/after photos, it calculates what percentage of the image is predicted as "flooded." If that percentage is at or above your warning threshold, it triggers a warning:

| Flooded area | Warning level | What it means |
|-------------|---------------|---------------|
| Under 5% | None | No significant flooding detected |
| 5% – 20% | Low | Some water detected; worth checking |
| 20% – 50% | Medium | Significant flooding; take seriously |
| Over 50% | High | Extensive flooding; urgent attention needed |

### Setting the warning threshold

You can change the threshold with an environment variable when starting the API:

```bash
# Windows PowerShell
$env:FLOOD_WARNING_THRESHOLD="10"
uvicorn serve:app --port 8000

# Mac / Linux
export FLOOD_WARNING_THRESHOLD=10
uvicorn serve:app --port 8000
```

The default threshold is **5%**.

### Where warnings appear

- **Web API (`/predict`)**: The JSON response includes `flood_detected`, `severity`, and `warning` fields.
- **Demo (`demo.py`)**: Prints a warning message to the terminal if flooded pixels exceed the threshold.
- **Alerts module (`alerts.py`)**: Can send warnings to a webhook URL, email (SMTP), or append to a log file. See the file for configuration.

---

## 8. Training on your own data (overview)

Training means showing the model many before/after photo pairs with hand-drawn "flood masks" so it learns what flooding looks like.

- **Synthetic training (built-in, no download):** `python train.py` — uses procedurally generated scenes. Good for proving the pipeline works, but not real flood data.
- **Real SpaceNet-8 training:** `python prepare_real_data.py --n-tiles 24 --out-dir real_sn8_dataset` downloads real labeled satellite tiles from a public bucket (no AWS account needed). Then train with `python train.py --data-dir real_sn8_dataset ...`.

Full technical details are in `docs/MANUAL.md` and `docs/USER_GUIDE.md`.

**Honest note:** This project's own real-data experiments found that small amounts of real data are not enough to reliably detect flooded buildings and roads. The architecture works, but more real data and computing time are needed before it is a dependable flood detector.

---

## 9. Maintenance checklist

Do these occasionally to keep the project healthy:

- **Every few months:** Re-run `pip install -r requirements.txt --upgrade` to get updated support packages.
- **After a real flood event:** If you collect new before/after photos and masks, retrain the model so it learns from the new examples.
- **Keep an eye on `training_log.csv`:** This file records every training run's loss and accuracy numbers. If a class (especially "flooded" or "building") stops being predicted, that's a warning sign called "class collapse."
- **Save your checkpoints:** Trained model files live in `checkpoints/`. Back them up — they can be large (~100+ MB each).
- **To update to a newer version of the software:** See Section 11.

---

## 10. Troubleshooting table

| Problem | Likely cause | Fix |
|---------|-------------|-----|
| `python: command not found` | Python not on your path | Use `python3` instead of `python`, or activate your virtual environment first |
| `ModuleNotFoundError: No module named 'torch'` | Support packages not installed | Run `pip install -r requirements.txt` inside the virtual environment |
| `python -m pytest tests/` fails | A test is failing | Read the error message; it names the exact test. Check `docs/MANUAL.md` §9 for known issues before assuming it's new |
| Training silently stops (no error message) | Computer ran out of memory | Lower `--batch-size` or `--image-size`. See `docs/INSTALL.md` §7 for a memory guide |
| API won't start / port already in use | Port 8000 is taken | Use a different port: `uvicorn serve:app --port 8001` |
| "No checkpoint at checkpoints/best.pt" | Model hasn't been trained yet | Run `python train.py` first, or use the API with random weights (predictions will not be meaningful) |
| PowerShell won't run activation script | Script execution disabled | Run PowerShell as Administrator: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Docker build fails | Missing files in image | Make sure all required `.py` files are present before building |

---

## 11. How to update to a newer version

When the project releases an updated version (new features, bug fixes, or a better-trained model), here is how to get it:

### Option A: You cloned with Git (recommended)

```bash
# 1. Save any local changes you made (optional but recommended)
git stash

# 2. Pull the latest version from GitHub
git pull origin main

# 3. Restore your changes if you stashed them
git stash pop

# 4. Re-install dependencies in case new packages were added
pip install -r requirements.txt

# 5. Re-verify
python -m pytest tests/ -v
```

If you have local changes that conflict with the update, Git will tell you. Resolve the conflicts, then continue.

### Option B: You downloaded a ZIP

1. Download the new ZIP from GitHub.
2. Extract it to a new folder.
3. Copy your `checkpoints/` folder, `.env`, and any custom data into the new folder.
4. Delete the old folder and rename the new one.
5. Re-create the virtual environment and re-install: `pip install -r requirements.txt`.

### Option C: Just updating the model file (checkpoint)

If only the trained model file (`checkpoints/best.pt`) has been updated and not the code:

1. Download the new `best.pt` from the GitHub Releases page (or wherever it is hosted).
2. Replace `checkpoints/best.pt` in your local copy.
3. Restart the API or re-run `demo.py` — it will automatically use the new checkpoint.

### Auto-update (future)

There is no built-in auto-updater yet. To be notified of new versions, watch the GitHub repository (click "Watch" → "Releases only" on the repo page) so you get emails when a new release is published.

---

## 12. How to report a bug

If something goes wrong, include:
1. What you were trying to do
2. The exact command you typed
3. The full error message (copy and paste, don't summarize)
4. Your operating system (Windows 11, macOS, Ubuntu, etc.)
5. A screenshot if helpful

Send this to the project maintainer or open an issue on GitHub.

---

## Frequently asked questions

**Q: Do I need a powerful computer?**
A: For demos and the API, any modern computer works. For training on real data, 8–16 GB RAM is recommended and a GPU makes it much faster.

**Q: Can I use this during an actual flood emergency?**
A: Not yet. This is a research prototype. It has not been validated on enough real flood data to be trusted for life-safety decisions.

**Q: Do I need an AWS account to download real data?**
A: No. The SpaceNet-8 bucket used by `prepare_real_data.py` is publicly accessible without credentials.

**Q: What does "best.pt" mean?**
A: It's the checkpoint file the training run decided was "best" based on its loss number. "Best" here means lowest loss during training — it does not mean the model is perfect or ready for real use.

---

## Where to go next

- `docs/USER_GUIDE.md` — detailed command-line usage
- `docs/MANUAL.md` — full technical log and honest findings
- `docs/DEPLOYMENT.md` — running on cloud platforms (Docker, etc.)
- `docs/RESOURCES.md` — where to find training data, samples, and demos
- `docs/PACKAGE_AND_FILE_REFERENCE.md` — every package and file explained