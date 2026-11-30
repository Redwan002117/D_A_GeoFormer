# Training compute: where to train, and how to make it faster

Vercel hosts the **dashboard**, not training. The deployed function is a
serverless Python runtime with a size limit, no GPU, an ephemeral filesystem
and a request timeout — it deliberately ships without PyTorch or a checkpoint.
Its jobs are: serve the UI, read Neon, write uploaded samples to Blob, and list
artifacts. Anything that touches the model runs somewhere else.

```
Train (GPU box / Colab) --best.pt--> Vercel Blob
        |                                  |
        +-- epoch rows --> Neon <----------+  dashboard reads DB + Blob

Upload from the dashboard --pre/post--> Blob
        |
Training machine: process_samples.py --download--> inference --> overlay --> Blob
```

## 1. Know what this machine can do

Measured on this repo's reference laptop (i5-6500, 4 cores, 8 GB RAM, CPU-only
PyTorch; `DualAxisGeoFormer` = 24.5 M parameters):

| Setting | Measured | 24 local tiles | 801 public tiles |
|---|---|---|---|
| 128 px, batch 2 | ~1.4 s/optimizer step | ~17 s/epoch | ~9.5 min/epoch |
| 256 px, batch 2 | ~4–5× the 128 px cost | ~1 min/epoch | ~35–40 min/epoch |

A 200-epoch 256 px run is therefore tens of hours locally versus roughly
1–3 hours on one free Colab T4 (rough estimate; exact speed varies). Each
checkpoint is ~295 MB, so on this machine's ~2.5 GB free disk, keep `best.pt`
and `last.pt`, upload milestone snapshots, then delete them.

Practical local ceiling: 128 px, batch 1–2, ~10–20 epochs on the 24-tile
subset. That is enough to validate changes, not to produce the final model.

## 2. Where to actually train

| Option | Cost | Use for |
|---|---|---|
| This laptop (CPU) | free | smoke tests, 1–2 epoch sanity runs, non-model work |
| Google Colab free T4 | free | the real training run (`notebooks/train_on_colab.ipynb` is already set up) |
| Kaggle GPU (30 h/week) | free | longer runs, keeps a persistent dataset |
| RunPod / Vast.ai / Lambda (RTX 3090/A4000) | ~$0.2–0.5/h | the final 200-epoch run, faster than free tiers |
| GitHub Actions | free | tests only — 2 cores, 6 h cap, no GPU |

A single consumer GPU with 8–16 GB VRAM is enough here: at 256 px, batch 16
fits comfortably with AMP, and you can push to `tf_efficientnet_b3` if there
is headroom.

## 2b. One-command worker (`geoformer`)

`pyproject.toml` ships a small operator CLI whose subcommands wrap the existing
scripts (so `train.py` and `prepare_real_data.py` stay the single
implementations). Install the checkout once and the whole loop becomes:

```bash
geoformer doctor --online     # environment report; --online tests Neon + Blob
geoformer init                # write DATABASE_URL / BLOB_READ_WRITE_TOKEN
geoformer data                # all 801 tiles (resumable with --append)
geoformer up --preset gpu     # doctor -> data -> train -> process samples
geoformer watch               # keep processing dashboard uploads
```

From a completely fresh machine, one line bootstraps everything:

```powershell
# Windows PowerShell
irm https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.ps1 | iex
```

```bash
# Linux / macOS / Colab (GEOFORMER_VENV=0 reuses Colab's environment)
curl -fsSL https://raw.githubusercontent.com/NotEmoliaN/D_A_GeoFormer/main/scripts/bootstrap.sh | bash
```

Unknown flags are forwarded to the wrapped script, so
`geoformer train --preset gpu --epochs 20 --resume checkpoints/last.pt` behaves
exactly like the long `python train.py ...` form. Presets:
`gpu` (256 px, AMP, effective batch 32), `local` (128 px, 24-tile CPU recipe),
`smoke` (synthetic, one epoch, no DB row, no upload).

`watch` is the long-running half of the closed loop: it polls `samples` for
`status = 'pending'`, runs inference with the local checkpoint, writes the
overlay to Blob and flips the row to `processed`. Leave it running on the GPU
machine and dashboard uploads are handled without manual commands.

### Running on Colab without a notebook

Google exposes a hosted MCP endpoint at
`https://colaboratory.googleapis.com/mcp`. Register it once and the agent can
create a runtime, run `bootstrap.sh`/`geoformer` inside it, and delete the
runtime afterwards — no browser tab and no long-lived notebook:

```sh
opencode mcp add colab --global --url https://colaboratory.googleapis.com/mcp
opencode mcp list        # then authorize it from /mcps
```

Requires the Colab API enabled in a Google Cloud project and OAuth sign-in.
If you would rather drive a notebook tab you already have open, register the
official local bridge instead (needs `uv` and `uvx`):

```sh
opencode mcp add colab-local --global -- uvx git+https://github.com/googlecolab/colab-mcp
```

The MCP path is optional; `notebooks/train_on_colab.ipynb` and the bootstrap
script above cover the same run without it. Blend the two only if you want the
agent to drive runtime creation; the training command is identical.

## 3. Faster training (built into `train.py`)

```bash
# GPU: mixed precision + effective batch 32 from micro-batches of 16
python train.py --data-dir real_sn8_dataset_full --image-size 256 \
  --batch-size 16 --grad-accum 2 --amp \
  --epochs 200 --lr 5e-4 --tversky-alpha 0.15 --tversky-beta 0.85 \
  --oversample-rare-classes --class-weights "1,2,2,4" \
  --checkpoint-metric min_f1 --augment --freeze-backbone-epochs 3 \
  --separate-flood-head --pretrained-backbone efficientnet_b0 \
  --upload-artifacts --log-csv training_log_geoformer_colab.csv
```

- `--amp` — CUDA fp16 autocast + `GradScaler`: roughly 2× faster and ~40 %
  less VRAM; ignored on CPU. The scaler state is saved in checkpoints, so a
  resume does not spend steps re-finding the loss scale.
- `--grad-accum N` — apply one optimizer step per N micro-batches, averaged.
  Same effective batch as a bigger GPU, same memory as a small one. If the
  last micro-batch of an epoch does not fill a group, it still steps once.
- `--freeze-backbone-epochs 3` — frozen pretrained encoder for the first
  epochs: fewer gradients, faster early epochs, and it protects ImageNet
  features from untrained-decoder noise.
- `--num-workers 2` — overlaps image decode/augmentation with GPU compute.
  Diminishing returns past 4; `pin_memory` is enabled automatically on CUDA.
- Image-size curriculum — train at 192 px for most epochs, then fine-tune
  5–10 epochs at 256 px with `--resume checkpoints/last.pt`. Inference is
  fully convolutional, so the 256 px fine-tune is what fixes the final scale.
- Turn off work you do not need for a smoke test: `--epochs 1`,
  `--synthetic-train-size 4`, `--image-size 64`.

Do **not** raise `--lr` just because the effective batch grew; the accumulated
gradient is already averaged. Scale LR only if you deliberately use a larger
real batch (roughly `sqrt` scaling, then verify coverage/F1).

## 4. Improving the model (highest expected return first)

1. **Use all 801 labeled tiles.** 24 tiles cannot generalize; 202 (Germany) +
   599 (Louisiana-East) is the complete public-labeled SpaceNet-8 set. The
   Colab notebook's first data cell downloads it into `real_sn8_dataset_full`
   (resumable with `--append`).
2. **Keep a pretrained encoder** (`--pretrained-backbone efficientnet_b0`,
   then try `tf_efficientnet_b3` if VRAM allows). Training a 24.5 M-parameter
   attention model from scratch on ~800 tiles is the main reason classes
   collapse.
3. **Keep the separate flood head** (`--separate-flood-head`) and
   `--checkpoint-metric min_f1`. The project history shows flooded is the
   class that collapses under a joint softmax, and `val_loss` selection can
   prefer a collapsed checkpoint.
4. **Rare-class handling**: `--oversample-rare-classes`, `--class-weights
   "1,2,2,4"`, Tversky `--tversky-alpha 0.15 --tversky-beta 0.85` (recall-
   oriented). Tune `--flood-tversky-beta`, `--flood-bce-weight` and
   `--flood-loss-fn unified_focal` one at a time, watching per-class
   **coverage** (`Pred imgs`), not just the aggregate F1.
5. **Augmentation**: `--augment` (D4), then `--mosaic-prob` / 
   `--copy-paste-prob` for building/flood copy-paste. Cheap and effective on a
   small dataset.
6. **Calibrate the decision threshold** per class on the validation split
   (e.g. a flooded logit threshold instead of plain argmax). This is a
   post-hoc, zero-training-cost F1 gain, especially for flooded. Not wired in
   yet: it needs to be stored with the checkpoint so inference applies the
   same threshold that was tuned.
7. **TTA and ensembling**: horizontal/vertical flips at inference, or average
   `best.pt` from 2–3 seeds/runs. Costs inference time only.
8. **Resume, do not restart.** `--resume checkpoints/last.pt --epochs <more>`
   continues epoch numbering, restores optimizer/EMA/AMP state, and appends to
   the same CSV. `--reinit-flood-head` is the escape hatch if only the flood
   head collapsed.

## 5. Closed loop after a run

```bash
# on the GPU machine (with BLOB_READ_WRITE_TOKEN set)
python db/upload_artifacts.py --no-plots            # or train.py --upload-artifacts
python db/migrate_csv_logs.py                        # epoch rows -> Neon

# back on the machine that has the checkpoint
python dashboard/process_samples.py --checkpoint checkpoints/best.pt
```

The dashboard then shows the new run, the artifact URLs, and any processed
samples — no redeploy needed, because it reads Neon and Blob at request time.
