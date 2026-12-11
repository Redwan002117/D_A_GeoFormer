"""Test Phase 2 model with pretrained MaxViT-Base backbone."""
from model_phase2 import build_dual_axis_geoformer
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print("Loading MaxViT-Base pretrained backbone (maxvit_base_tf_224.in21k)...")

model, cfg = build_dual_axis_geoformer(pretrained=True, device=device)
print("Model loaded successfully!")
print(f"  Backbone: {cfg.pretrained_backbone}")
print(f"  Separate flood head: {cfg.separate_flood_head}")
print(f"  Use grid attention: {cfg.use_grid_attention}")
print(f"  Parameters: {model.num_parameters():,}")

model.eval()
pre = torch.randn(2, 3, 256, 256, device=device)
post = torch.randn(2, 3, 256, 256, device=device)

with torch.no_grad():
    out = model(pre, post, record_attention=True)

print(f"\nForward pass (batch=2):")
print(f"  logits:           {tuple(out['logits'].shape)}")
print(f"  grid_saliency:    {tuple(out['grid_saliency'].shape)}")
print(f"  all_grid_saliency:")
for i, s in enumerate(out["all_grid_saliency"]):
    print(f"    stage {i}: {tuple(s.shape)}")
print(f"  all_block_attn:")
for i, a in enumerate(out["all_block_attn"]):
    print(f"    stage {i}: {tuple(a.shape)}")

# Verify class indices are 0-3
pred = out["logits"].argmax(dim=1)
unique = torch.unique(pred).tolist()
print(f"\nPredicted class indices: {sorted(unique)}")
assert set(unique) <= {0, 1, 2, 3}, f"Unexpected class indices: {unique}"
print("\nAll Phase 2 checks PASSED")
