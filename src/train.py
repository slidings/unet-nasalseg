"""
train.py
Trains UNet on 2D axial PNG slices for sinus segmentation (binary).
Saves best checkpoint gated by val Dice + FP ceiling on empty slices.
"""
 
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
 
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
 
from unet.unet_model import UNet
 
# ── Config ────────────────────────────────────────────────────────────────────
TRAIN_IMG_DIR = "../data/png/train/images"
TRAIN_MSK_DIR = "../data/png/train/masks"
VAL_IMG_DIR   = "../data/png/val/images"
VAL_MSK_DIR   = "../data/png/val/masks"
 
CHECKPOINT    = "unet_sinus.pth"
 
EPOCHS      = 50
BATCH_SIZE  = 16
IMG_SIZE    = 256
LR          = 1e-4
NUM_WORKERS = 6
FP_CEILING  = 0.05   # reject save if >5% of empty-slice pixels fire
# ─────────────────────────────────────────────────────────────────────────────
 
 
class SegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, augment=False):
        self.img_dir  = img_dir
        self.mask_dir = mask_dir
        self.files    = sorted(os.listdir(img_dir))
 
        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.RandomScale(scale_limit=0.1, p=0.5),
                A.RandomCrop(height=192, width=192, p=0.4),
                A.Resize(IMG_SIZE, IMG_SIZE),
                A.ElasticTransform(alpha=30, sigma=5, p=0.3),
                A.RandomBrightnessContrast(p=0.5),
                A.GaussNoise(p=0.3),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(IMG_SIZE, IMG_SIZE),
                ToTensorV2()
            ])
 
    def __len__(self):
        return len(self.files)
 
    def __getitem__(self, idx):
        fname = self.files[idx]
        img  = cv2.imread(os.path.join(self.img_dir,  fname), 0)
        mask = cv2.imread(os.path.join(self.mask_dir, fname), 0)
 
        mask = (mask > 0).astype(np.uint8)
 
        transformed = self.transform(image=img, mask=mask)
        img  = transformed["image"].float() / 255.0      # (1, H, W)
        mask = transformed["mask"].float().unsqueeze(0)  # (1, H, W)
 
        return img, mask
 
 
####################
## Loss functions ##
####################
 
def focal_tversky_loss(pred, target, alpha=0.85, gamma=1, eps=1e-6):
    pred   = torch.sigmoid(pred).view(-1)
    target = target.view(-1)
    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    fp = (pred * (1 - target)).sum()
    tversky = (tp + eps) / (tp + alpha * fn + (1 - alpha) * fp + eps)
    return (1 - tversky) ** gamma
 
def combined_loss(pred, target):
    weight = torch.tensor([8.0], device=pred.device)
    bce    = F.binary_cross_entropy_with_logits(pred, target, pos_weight=weight)
    ftl    = focal_tversky_loss(pred, target)
    return bce
 
 
######################
## Validation metrics
######################
 
def compute_dice(pred_logits, target, threshold=0.5, eps=1e-6):
    pred   = (torch.sigmoid(pred_logits) > threshold).float().view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return ((2 * intersection + eps) / (pred.sum() + target.sum() + eps)).item()
 
def compute_fp_rate(pred_logits, threshold=0.5):
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    return pred.mean().item()
 
def validate(model, val_loader, device):
    model.eval()
    dice_scores, fp_rates = [], []
 
    with torch.no_grad():
        for imgs, masks in tqdm(val_loader, desc="Validation"):
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
 
            has_fg    = masks.view(masks.size(0), -1).sum(dim=1) > 0
            pos_preds = preds[has_fg];  pos_masks = masks[has_fg]
            neg_preds = preds[~has_fg]
 
            if pos_preds.shape[0] > 0:
                dice_scores.append(compute_dice(pos_preds, pos_masks))
            if neg_preds.shape[0] > 0:
                fp_rates.append(compute_fp_rate(neg_preds))
 
    mean_dice = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0
    mean_fp   = sum(fp_rates)    / len(fp_rates)    if fp_rates    else 0.0
    return mean_dice, mean_fp
 
 
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
 
    train_loader = DataLoader(SegDataset(TRAIN_IMG_DIR, TRAIN_MSK_DIR, augment=True),
                              batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(SegDataset(VAL_IMG_DIR,   VAL_MSK_DIR,  augment=False),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
 
    model     = UNet(n_channels=1, n_classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    best_dice = 0.0
 
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
 
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}"):
            imgs, masks = imgs.to(device), masks.to(device)
            loss = combined_loss(model(imgs), masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
 
        dice, fp_rate = validate(model, val_loader, device)
        print(f"Epoch {epoch} | Loss: {epoch_loss / len(train_loader):.4f} | "
              f"Val Dice: {dice:.4f} | Val FP rate: {fp_rate:.4f}")
 
        if dice > best_dice and fp_rate <= FP_CEILING:
            best_dice = dice
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"  → Best model saved (Dice={dice:.4f}, FP={fp_rate:.4f})")
        elif dice > best_dice:
            print(f"  → Dice improved but FP too high ({fp_rate:.4f} > {FP_CEILING}), skipping save")
 
    print(f"\nDone. Best val Dice: {best_dice:.4f}")
 