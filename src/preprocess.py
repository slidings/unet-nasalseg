"""
preprocess.py
Converts paired NRRD volumes → 2D axial PNG slices, split into train/val/test.
"""

import json
import random
from pathlib import Path

import nrrd
import numpy as np
from PIL import Image
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
IMAGES_DIR  = Path(r"../data/nrrd/images")
LABELS_DIR  = Path(r"../data/nrrd/labels")
OUTPUT_DIR  = Path(r"../data/png")

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# test = remainder

SKIP_EMPTY   = False     # drop slices with no foreground
MIN_FG_RATIO = 0.001    # min foreground pixel ratio to keep a slice
SEED         = 0
random.seed(SEED)
# ─────────────────────────────────────────────────────────────────────────────


def normalize_uint8(vol):
    v = vol.astype(np.float32)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-6:
        return np.zeros_like(v, dtype=np.uint8)
    return ((v - lo) / (hi - lo) * 255).astype(np.uint8)


def load_nrrd_axial(path):
    """Load NRRD and return volume in (Z, H, W) axial order."""
    data, _ = nrrd.read(str(path))
    return np.transpose(data, (2, 1, 0))  # (X,Y,Z) → (Z,Y,X)

def resize_and_pad(img, size=256, is_mask=False):
    h, w = img.shape
    scale = size / max(h, w)

    new_h = int(h * scale)
    new_w = int(w * scale)

    img = Image.fromarray(img)

    if is_mask:
        img = img.resize((new_w, new_h), Image.NEAREST)
    else:
        img = img.resize((new_w, new_h), Image.BILINEAR)

    new_img = Image.new("L", (size, size))  # black background
    new_img.paste(img, ((size - new_w) // 2, (size - new_h) // 2))

    return new_img

pairs = []
for p in IMAGES_DIR.glob("*.nrrd"):
    lbl_name = p.name.replace("_img", "_seg")
    lbl_path = LABELS_DIR / lbl_name

    if lbl_path.exists():
        pairs.append((p, lbl_path))
    else:
        print(f"[WARN] Missing label for {p.name}")

pairs = sorted(pairs)

random.shuffle(pairs)
n = len(pairs)
n_train = int(n * TRAIN_RATIO)
n_val   = int(n * VAL_RATIO)

splits = (
    [("train", p) for p in pairs[:n_train]] +
    [("val",   p) for p in pairs[n_train:n_train + n_val]] +
    [("test",  p) for p in pairs[n_train + n_val:]]
)

manifest = {"train": [], "val": [], "test": []}

for split, (img_path, lbl_path) in tqdm(splits):
    img_vol = normalize_uint8(load_nrrd_axial(img_path))
    # We only care about left and right maxillary sinus (1 and 2). Binarise to maxillary sinus as positive
    lbl_vol = load_nrrd_axial(lbl_path)
    msk_vol = np.isin(lbl_vol, [1, 2]).astype(np.uint8) * 255

    for z in range(img_vol.shape[0]):
        msk_slice = msk_vol[z]
        if SKIP_EMPTY and (msk_slice > 0).sum() / msk_slice.size < MIN_FG_RATIO:
            continue

        name = f"{img_path.stem}_{z:04d}.png"
        img_slice = resize_and_pad(img_vol[z], size=256, is_mask=False)
        msk_slice = resize_and_pad(msk_slice, size=256, is_mask=True)

        for subdir, arr in [("images", img_slice), ("masks", msk_slice)]:
            out = OUTPUT_DIR / split / subdir
            out.mkdir(parents=True, exist_ok=True)
            arr.save(out / name)

        manifest[split].append(name)


print(f"Done — train: {len(manifest['train'])} | val: {len(manifest['val'])} | test: {len(manifest['test'])} slices")