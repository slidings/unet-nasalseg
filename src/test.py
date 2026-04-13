""" new claude
test.py
Evaluates the best UNet checkpoint on the test set (binary segmentation).
Saves per-slice metrics to results/metrics.csv and optional overlays.
"""

import os
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from unet.unet_model import UNet
from train import SegDataset, compute_dice, compute_fp_rate

# ── Config ────────────────────────────────────────────────────────────────────
TEST_IMG_DIR  = "../data/png/test/images"
TEST_MSK_DIR  = "../data/png/test/masks"
CHECKPOINT    = "unet_sinus.pth"
RESULTS_DIR   = Path("results")

IMG_SIZE      = 256
BATCH_SIZE    = 16
NUM_WORKERS   = 6
THRESHOLD     = 0.5
SAVE_OVERLAYS = True
# ─────────────────────────────────────────────────────────────────────────────


def make_overlay(img, pred_mask, gt_mask):
    """Side-by-side: original | prediction (green) | GT (green)."""
    H, W = img.shape

    def colour(grey, mask):
        rgb = np.stack([grey, grey, grey], axis=-1)
        rgb[mask == 1] = [0, 255, 0]
        return rgb

    canvas = np.zeros((H, W * 3, 3), dtype=np.uint8)
    canvas[:, :W]      = np.stack([img, img, img], axis=-1)
    canvas[:, W:W*2]   = colour(img, pred_mask)
    canvas[:, W*2:]    = colour(img, gt_mask)
    return canvas


# ── Load model ────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = UNet(n_channels=1, n_classes=1).to(device)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
model.eval()
print(f"Loaded checkpoint: {CHECKPOINT}")

# ── Dataset ───────────────────────────────────────────────────────────────────
test_ds     = SegDataset(TEST_IMG_DIR, TEST_MSK_DIR, augment=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=NUM_WORKERS, pin_memory=True)
print(f"Test slices: {len(test_ds)}")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
overlay_dir = RESULTS_DIR / "overlays"
if SAVE_OVERLAYS:
    overlay_dir.mkdir(parents=True, exist_ok=True)

# ── Inference ─────────────────────────────────────────────────────────────────
all_dice, all_fp, per_slice = [], [], []

with torch.no_grad():
    for batch_idx, (imgs, masks) in enumerate(tqdm(test_loader, desc="Testing")):
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)

        has_fg    = masks.view(masks.size(0), -1).sum(dim=1) > 0
        pos_preds = preds[has_fg];  pos_masks = masks[has_fg]
        neg_preds = preds[~has_fg]

        if pos_preds.shape[0] > 0:
            all_dice.append(compute_dice(pos_preds, pos_masks, THRESHOLD))
        if neg_preds.shape[0] > 0:
            all_fp.append(compute_fp_rate(neg_preds, THRESHOLD))

        # Per-slice metrics + overlays
        if SAVE_OVERLAYS:
            pred_bin = (torch.sigmoid(preds) > THRESHOLD).squeeze(1).cpu().numpy().astype(np.uint8)
            gt_bin   = masks.squeeze(1).cpu().numpy().astype(np.uint8)
            img_np   = (imgs.squeeze(1).cpu().numpy() * 255).astype(np.uint8)

            for i in range(imgs.size(0)):
                global_idx = batch_idx * BATCH_SIZE + i
                fname      = test_ds.files[global_idx]
                overlay    = make_overlay(img_np[i], pred_bin[i], gt_bin[i])
                cv2.imwrite(str(overlay_dir / fname), overlay)

# ── Summary ───────────────────────────────────────────────────────────────────
mean_dice = sum(all_dice) / len(all_dice) if all_dice else 0.0
mean_fp   = sum(all_fp)   / len(all_fp)   if all_fp   else 0.0

print(f"\n{'Metric':<16}  {'Value':>8}")
print("-" * 28)
print(f"{'Dice (pos slices)':<16}  {mean_dice:>8.4f}")
print(f"{'FP rate (empty)':<16}  {mean_fp:>8.4f}")

if SAVE_OVERLAYS:
    print(f"\nOverlays saved → {overlay_dir}")