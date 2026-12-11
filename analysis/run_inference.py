"""
D_A_GeoFormer -- Analysis / Inference Script

Loads a trained checkpoint and runs inference on pre/post image pairs.
Designed to work with both synthetic smoke-test data and real SpaceNet-8 tiles.

Usage:
    .venv\\Scripts\\python.exe -m analysis.run_inference \\
        --checkpoint checkpoints/smoke/best.pt \\
        --pre data/sample_pre.tif --post data/sample_post.tif \\
        --output analysis/output_prediction.png

    # Or run on synthetic data for a quick sanity check:
    .venv\\Scripts\\python.exe -m analysis.run_inference --synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Ensure the repo root is on the path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model import DualAxisGeoFormer as GeoFormer, GeoFormerConfig  # noqa: E402


CLASS_NAMES = ["background", "building", "road", "flooded"]
CLASS_COLORS = {
    "background": (0, 0, 0),        # black
    "building":   (128, 128, 128),  # gray
    "road":       (255, 255, 0),    # yellow
    "flooded":    (0, 0, 255),      # blue
}


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[GeoFormer, GeoFormerConfig]:
    """Load a checkpoint and return the model (in eval mode) and its config."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config_dict = ckpt.get("config_dict", ckpt.get("config", {}))
    cfg = GeoFormerConfig(**config_dict) if isinstance(config_dict, dict) else GeoFormerConfig()

    model = GeoFormer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Prefer EMA weights if available (they're the "production" weights)
    ema_state = ckpt.get("ema_state")
    if ema_state is not None:
        model.load_state_dict(ema_state, strict=False)
        print(f"[inference] Loaded EMA weights from checkpoint (epoch {ckpt.get('epoch', '?')})")
    else:
        print(f"[inference] Loaded raw model weights from checkpoint (epoch {ckpt.get('epoch', '?')})")

    return model, cfg


def load_image_pair(pre_path: Path, post_path: Path, image_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Load pre/post image pair as tensors (C, H, W) in [0, 1] range."""
    def load_one(p: Path) -> torch.Tensor:
        img = Image.open(p).convert("RGB")
        if image_size is not None:
            img = img.resize((image_size, image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

    pre = load_one(pre_path)
    post = load_one(post_path)
    return pre, post


def run_inference(model: GeoFormer, pre: torch.Tensor, post: torch.Tensor, device: torch.device) -> dict:
    """Run inference and return predictions as numpy arrays."""
    pre = pre.to(device)
    post = post.to(device)

    with torch.no_grad():
        out = model(pre, post)

    if model.cfg.separate_flood_head:
        structure_logits = out["structure_logits"]  # (B, 3, H, W)
        flood_logit = out["flood_logit"]            # (B, 1, H, W)

        structure_probs = F.softmax(structure_logits, dim=1)
        flood_prob = torch.sigmoid(flood_logit)

        # Combine: take argmax over structure, then override with flood where confident
        structure_pred = structure_probs.argmax(dim=1)  # (B, H, W): 0=bg,1=building,2=road
        flood_mask = flood_prob > 0.5                   # (B, 1, H, W)

        # Build 4-class prediction: flooded overrides structure
        pred = structure_pred.clone()
        pred[flood_mask.squeeze(1)] = 3  # class 3 = flooded

        result = {
            "structure_probs": structure_probs.cpu().numpy(),
            "flood_prob": flood_prob.cpu().numpy(),
            "prediction": pred.cpu().numpy(),
        }
    else:
        logits = out["logits"]  # (B, 4, H, W)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        result = {
            "probs": probs.cpu().numpy(),
            "prediction": pred.cpu().numpy(),
        }

    return result


def save_prediction_visualization(prediction: np.ndarray, output_path: Path) -> None:
    """Save a colorized prediction mask as a PNG."""
    pred = prediction[0]  # (H, W)
    h, w = pred.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)

    for class_idx, class_name in enumerate(CLASS_NAMES):
        mask = pred == class_idx
        color_img[mask] = CLASS_COLORS[class_name]

    Image.fromarray(color_img).save(output_path)
    print(f"[inference] Saved visualization to {output_path}")


def generate_synthetic_pair(image_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a synthetic pre/post image pair for smoke testing."""
    rng = np.random.default_rng(42)
    pre = rng.random((1, 3, image_size, image_size), dtype=np.float32)
    # Post: slightly modified version of pre (simulate change)
    post = pre + 0.1 * rng.random((1, 3, image_size, image_size), dtype=np.float32)
    post = np.clip(post, 0, 1)
    return torch.from_numpy(pre), torch.from_numpy(post)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained GeoFormer checkpoint")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/smoke/best.pt"),
                        help="Path to .pt checkpoint (default: checkpoints/smoke/best.pt)")
    parser.add_argument("--pre", type=Path, help="Path to pre-event image")
    parser.add_argument("--post", type=Path, help="Path to post-event image")
    parser.add_argument("--image-size", type=int, default=64, help="Resize images to this size")
    parser.add_argument("--output", type=Path, default=Path("analysis/output_prediction.png"),
                        help="Output visualization path")
    parser.add_argument("--synthetic", action="store_true",
                        help="Run on synthetic data (no --pre/--post needed)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[inference] Device: {device}")

    model, cfg = load_checkpoint(args.checkpoint, device)

    if args.synthetic:
        print(f"[inference] Running on synthetic data ({args.image_size}x{args.image_size})")
        pre, post = generate_synthetic_pair(args.image_size)
    else:
        if not args.pre or not args.post:
            parser.error("--pre and --post are required when not using --synthetic")
        print(f"[inference] Loading {args.pre} and {args.post}")
        pre, post = load_image_pair(args.pre, args.post, args.image_size)

    result = run_inference(model, pre, post, device)
    pred = result["prediction"]

    # Print class distribution
    unique, counts = np.unique(pred[0], return_counts=True)
    total = pred.size
    dist = {CLASS_NAMES[int(u)]: f"{c / total * 100:.1f}%" for u, c in zip(unique, counts)}
    print(f"[inference] Class distribution: {dist}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_prediction_visualization(pred, args.output)
    print(f"[inference] Done. Output: {args.output}")


if __name__ == "__main__":
    main()