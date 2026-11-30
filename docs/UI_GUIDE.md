# Dual-Axis GeoFormer — Web UI Guide

Run the model entirely from your browser — no terminal commands needed after the server starts.

---

## 1. Start the UI

```bash
# 1. Start the API server (serves both the UI and the prediction endpoint)
uvicorn serve:app --port 8000

# 2. Open in your browser
http://localhost:8000/
```

The UI is a single-page application served at `GET /`. It talks to `/health`, `/model-info`, and `/predict` on the same origin.

**Requirements:** A trained checkpoint at `checkpoints/best.pt` (or set `GEOFORMER_CHECKPOINT` env var). Without a checkpoint, the model runs with random weights and predictions will not be meaningful.

---

## 2. Layout Overview

| Section | What it does |
|---------|-------------|
| **Header** | API health indicator (live dot) + settings button |
| **Left — Upload** | Upload pre-event & post-event images, run detection |
| **Right — Results** | Flood warning banner, per-class stats, prediction image, compare slider |
| **Bottom — History** | Recent detections stored in your browser |
| **Settings modal** | Threshold, API URL, auto-run, grid overlay |

---

## 3. Step-by-Step Usage

### Step 1 — Upload images

Drag and drop, or click to select:

- **Pre-event image** — the "before" photo (dry conditions)
- **Post-event image** — the "after" photo (during/after flood)

Both must be uploaded before detection can run. Thumbnails appear automatically.

### Step 2 — Run detection

Click **Run Detection** (or press **Ctrl+Enter**). The button shows a spinner while the server processes — the browser never hangs.

### Step 3 — Read the results

| Element | Meaning |
|---------|---------|
| **Alert banner** | Flood warning with severity (NONE / LOW / MEDIUM / HIGH) |
| **Stats cards** | Percentage of each class: Flooded, Building, Road, Background |
| **Prediction image** | Color-coded segmentation map |
| **Compare view** | Split-slider to reveal prediction over the post-event image |

**Color key:**
| Color | Class | Meaning |
|-------|-------|---------|
| Light gray/white | Background | Ordinary dry ground |
| Gray-green | Building | Building footprint |
| Dark teal | Road | Road or path |
| Blue | Flooded | Area predicted as underwater |

---

## 4. Flood Warnings (Auto-Detect)

The system automatically calculates the flooded-pixel percentage and warns you when it crosses your threshold.

| Severity | Flooded area | What it means |
|----------|-------------|---------------|
| **None** | Under threshold % | No significant flooding detected |
| **Low** | 5% – 20% | Some water detected; worth checking |
| **Medium** | 20% – 50% | Significant flooding; take seriously |
| **High** | Over 50% | Extensive flooding; urgent attention needed |

Default threshold: **5%**. Change it in Settings (see §6).

**Warning appears in:**
- The alert banner (top of results)
- The JSON API response (`flood_detected`, `flood_percentage`, `severity`, `warning` fields)
- A toast notification at the bottom of the screen

---

## 5. Compare View (Split Slider)

Click **Compare view** to reveal a split-slider:

- **Left side:** Post-event image
- **Right side:** Prediction overlay
- **Handle:** Drag left/right to adjust the split

Use this to visually verify where the model detected flooding relative to the actual post-event scene.

**Controls:**
| Control | Action |
|---------|--------|
| Drag slider handle | Adjust split position |
| Click on the compare area | Jump slider to that position |
| **Show grid** checkbox | Toggle grid overlay on the prediction |

---

## 6. Settings

Click the ⚙️ button in the header to open Settings:

| Setting | Default | What it does |
|---------|---------|-------------|
| **Flood warning threshold** | 5% | Warn when flooded % is at or above this value |
| **API URL** | `/predict` | Endpoint for predictions (same-origin by default) |
| **Auto-run on upload** | On | Automatically run detection when both images are uploaded |
| **Show confidence grid** | On | Toggle grid overlay in compare view |

Settings are saved in your browser's localStorage and persist across sessions.

---

## 7. Download Results

| Button | What it downloads |
|--------|-----------------|
| **Download overlay** | Prediction image as PNG |
| **Download report** | Full detection results as JSON (timestamp, percentages, severity, warning, threshold) |

---

## 8. History

Recent detections appear at the bottom of the page with:
- Time of detection
- Flooded percentage
- Severity badge

History is stored in your browser's localStorage (up to 50 entries). Click **Clear history** to reset it.

> ⚠️ History is local to your browser — it does not sync across devices or persist if you clear browser data.

---

## 9. Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| **Ctrl+Enter** | Run detection (when both images are uploaded) |
| **Esc** | Close settings modal |

---

## 10. API Endpoints Used by the UI

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `GET /` | — | Serves the UI (`static/index.html`) |
| `GET /health` | — | API status + model info |
| `GET /model-info` | — | Structured metadata: parameters, device, checkpoint, threshold, data source |
| `POST /predict` | Multipart form (`pre`, `post`) | Runs inference; returns class fractions, flood detection, overlay PNG |

---

## 11. Troubleshooting

| Problem | Fix |
|---------|-----|
| **API unreachable** (red dot in header) | Start the server: `uvicorn serve:app --port 8000` |
| **Run Detection button disabled** | Upload both pre-event and post-event images first |
| **No meaningful predictions** | Train a checkpoint first (`python train.py`) — without one, the model uses random weights |
| **Browser hangs during detection** | Should not happen — predictions run asynchronously. If it does, reduce image size or check server logs |
| **Compare slider not moving** | Click **Compare view** first to enable it |
| **Settings don't persist** | Your browser may be blocking localStorage (private/incognito mode) |

---

## 12. Honest Limitations

- The UI is a **visualization layer** on top of the model. It does not improve model accuracy.
- Without a trained checkpoint (`checkpoints/best.pt`), predictions use randomly initialized weights and are **not reliable**.
- This is a research prototype — **not for emergency use** without validation on real flood data.
- History and settings are stored in your browser only; they do not sync across devices.

---

## 13. Quick Reference

```
Open browser → http://localhost:8000/
  ├── Upload pre + post images
  ├── Press Ctrl+Enter (or click Run Detection)
  ├── Read flood warning banner & stats
  ├── Use Compare view slider to inspect
  └── Download overlay PNG or JSON report
```

---

This UI guide corresponds to the current version of `serve.py` and `static/index.html` in the repository. For backend API details, see `serve.py` and `README.md`.