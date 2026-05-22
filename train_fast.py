"""
=============================================================
MODULE 6 — train_fast_cnn.py
Edge VLA: Fine-tune the FastIntentClassifier on collected data
=============================================================

OVERVIEW
--------
Takes the JSONL dataset collected by gazebo_demo.py (Module 5)
and fine-tunes the MobileNetV3-Small head from Module 1 on your
own gesture footage.

Two training modes:
    head_only  — freeze backbone, train only the 4-layer head.
                 Fast (~5 min on CPU for 1000 frames). Use this first.
    full       — unfreeze entire backbone + head, lower LR.
                 Better accuracy, needs a GPU, ~30 min.

PIPELINE
--------
1. Load .corrected.jsonl  (produced by --label in Module 5)
   or the raw .jsonl if labels were generated automatically.
2. GestureDataset: reads frame_path + label, applies augmentation.
3. Stratified 80/20 train/val split.
4. Training loop with:
     • cosine LR schedule
     • label smoothing cross-entropy
     • early stopping (patience=5)
5. Save best checkpoint as fast_intent_weights.pt
6. Print per-class accuracy on val set.

RUN
---
    # Train head only (fast, CPU-friendly):
    python train_fast_cnn.py --dataset ~/.gazebo_vla/dataset_*.corrected.jsonl

    # Full fine-tune (GPU recommended):
    python train_fast_cnn.py --dataset ~/.gazebo_vla/dataset_*.corrected.jsonl \
                             --mode full --epochs 30 --lr 1e-4

    # Then use the weights:
    python gazebo_demo.py --fast_weights fast_intent_weights.pt ...

DEPENDENCIES
------------
    conda install pytorch torchvision -c pytorch
    pip install pillow opencv-python scikit-learn
    inference_engine.py (Module 1 v3) — for FastIntentClassifier + INTENT_CLASSES
=============================================================
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[ERROR] torch/torchvision not found.")
    sys.exit(1)

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[ERROR] Pillow not found.")
    sys.exit(1)

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

try:
    from inference_engine import (
        FastIntentClassifier,
        INTENT_CLASSES,
        N_CLASSES,
        FAST_SIZE,
        _IMAGENET_MEAN,
        _IMAGENET_STD,
    )
except ImportError as e:
    print(f"[ERROR] inference_engine.py not found: {e}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

_TRAIN_TRANSFORMS = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    T.RandomGrayscale(p=0.05),
    T.Resize(FAST_SIZE),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

_VAL_TRANSFORMS = T.Compose([
    T.Resize(FAST_SIZE),
    T.ToTensor(),
    T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


class GestureDataset(Dataset):
    """
    Reads a JSONL dataset file (produced by Module 5).

    Each record must have:
        frame_path : str   — path to saved JPEG frame (224×224)
        label      : str   — corrected intent class, or None (skipped)
    """

    def __init__(self, records: list, transforms: T.Compose):
        self._records    = records
        self._transforms = transforms
        self._class_to_idx = {cls: i for i, cls in enumerate(INTENT_CLASSES)}

    def __len__(self):
        return len(self._records)

    def __getitem__(self, idx):
        rec   = self._records[idx]
        label = rec.get("label") or rec.get("intent")   # fall back to auto-label
        cls_idx = self._class_to_idx.get(label, N_CLASSES - 1)   # Unknown = last

        frame_path = rec.get("frame_path", "")
        try:
            img = Image.open(frame_path).convert("RGB")
        except Exception:
            img = Image.new("RGB", FAST_SIZE, (128, 128, 128))

        tensor = self._transforms(img)
        return tensor, cls_idx


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records(dataset_paths: List[str]) -> List[dict]:
    records = []
    for path in dataset_paths:
        p = Path(path)
        if not p.exists():
            print(f"[TRAIN] File not found: {p}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    # Only include records with a label (auto or corrected)
                    if rec.get("label") or rec.get("intent") not in (None, "Unknown"):
                        records.append(rec)
                except json.JSONDecodeError:
                    pass
    print(f"[TRAIN] Loaded {len(records)} labelled records.")
    return records


def stratified_split(
    records: List[dict], val_frac: float = 0.2, seed: int = 42
) -> Tuple[List[dict], List[dict]]:
    """80/20 split stratified by label."""
    from collections import defaultdict
    rng     = random.Random(seed)
    buckets = defaultdict(list)
    for rec in records:
        label = rec.get("label") or rec.get("intent") or "Unknown"
        buckets[label].append(rec)

    train, val = [], []
    for label, recs in buckets.items():
        recs = recs[:]
        rng.shuffle(recs)
        n_val = max(1, int(len(recs) * val_frac))
        val.extend(recs[:n_val])
        train.extend(recs[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model:       FastIntentClassifier,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    device:      str,
    epochs:      int,
    lr:          float,
    label_smoothing: float = 0.1,
    patience:    int = 5,
    out_path:    str = "fast_intent_weights.pt",
):
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_acc = 0.0
    no_improve   = 0

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total   = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss    += loss.item() * imgs.size(0)
            preds          = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total   += imgs.size(0)

        scheduler.step()
        train_acc  = train_correct / max(train_total, 1) * 100
        train_loss /= max(train_total, 1)

        # ── Validate ──
        model.eval()
        val_correct = 0
        val_total   = 0
        per_class_correct = [0] * N_CLASSES
        per_class_total   = [0] * N_CLASSES

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits = model(imgs)
                preds  = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total   += imgs.size(0)
                for pred, label in zip(preds.cpu(), labels.cpu()):
                    per_class_total[label.item()]   += 1
                    if pred.item() == label.item():
                        per_class_correct[label.item()] += 1

        val_acc = val_correct / max(val_total, 1) * 100

        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"train_acc={train_acc:.1f}%  "
            f"val_acc={val_acc:.1f}%  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve   = 0
            torch.save(model.state_dict(), out_path)
            print(f"  ✓ New best ({val_acc:.1f}%) — saved to {out_path}")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping (no improvement for {patience} epochs).")
                break

    print(f"\n── Best val accuracy: {best_val_acc:.1f}% ──")
    print("\nPer-class accuracy (on val set):")
    for i, cls in enumerate(INTENT_CLASSES):
        total   = per_class_total[i]
        correct = per_class_correct[i]
        acc     = correct / total * 100 if total > 0 else 0.0
        bar     = "█" * int(acc / 5)
        print(f"  {cls:<24s}  {acc:5.1f}%  {bar}  ({correct}/{total})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Fine-tune FastIntentClassifier")
    ap.add_argument("--dataset", type=str, nargs="+", required=True,
                    help="Path(s) to .jsonl dataset files (glob ok)")
    ap.add_argument("--mode",    type=str, default="head_only",
                    choices=["head_only", "full"],
                    help="head_only: freeze backbone; full: train everything")
    ap.add_argument("--epochs",  type=int, default=20)
    ap.add_argument("--lr",      type=float, default=3e-4,
                    help="Learning rate (head_only); use 1e-4 for full mode")
    ap.add_argument("--batch",   type=int, default=32)
    ap.add_argument("--device",  type=str, default=None)
    ap.add_argument("--out",     type=str, default="fast_intent_weights.pt",
                    help="Output path for the best checkpoint")
    ap.add_argument("--patience",type=int, default=5,
                    help="Early stopping patience (epochs)")
    args = ap.parse_args()

    # Device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[TRAIN] Device: {device}")

    # Expand globs
    import glob
    paths = []
    for pattern in args.dataset:
        expanded = glob.glob(pattern)
        paths.extend(expanded if expanded else [pattern])

    records = load_records(paths)
    if len(records) < 10:
        print("[TRAIN][ERROR] Need at least 10 labelled records. Collect more data.")
        sys.exit(1)

    train_recs, val_recs = stratified_split(records)
    print(f"[TRAIN] Split: {len(train_recs)} train / {len(val_recs)} val")

    train_ds = GestureDataset(train_recs, _TRAIN_TRANSFORMS)
    val_ds   = GestureDataset(val_recs,   _VAL_TRANSFORMS)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=2, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                              num_workers=2, pin_memory=(device == "cuda"))

    # Build model
    print("[TRAIN] Building FastIntentClassifier (MobileNetV3-Small, pretrained)...")
    model = FastIntentClassifier(n_classes=N_CLASSES, pretrained=True)

    if args.mode == "full":
        model.unfreeze_backbone()
        lr = args.lr if args.lr != 3e-4 else 1e-4   # safer default for full
        print("[TRAIN] Mode: FULL (all parameters trainable)")
    else:
        lr = args.lr
        print("[TRAIN] Mode: HEAD_ONLY (backbone frozen)")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Trainable params: {trainable:,} / {total:,}")

    train(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        device       = device,
        epochs       = args.epochs,
        lr           = lr,
        patience     = args.patience,
        out_path     = args.out,
    )

    print(f"\n[TRAIN] Done. Load with:")
    print(f"  python gazebo_demo.py --fast_weights {args.out} ...")


if __name__ == "__main__":
    main()