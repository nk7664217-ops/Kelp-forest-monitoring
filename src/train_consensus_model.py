"""
Training Pipeline for Kelp Forest Segmentation U-Net on High-Consensus Annotations (T >= 4).

Trains a lightweight U-Net on satellite images using:
- 52-sample training split and 12-sample validation split from data/splits_consensus.json
- Consensus masks generated from Zooniverse Floating Forests where mark consensus score >= 4
- Severely degraded scenes excluded with documented criteria (overcast, sensor saturation, no consensus marks)
- Data augmentations (random flips and 90-degree rotations)
- Combined BCEWithLogitsLoss + DiceLoss for class imbalance
- AdamW optimizer with Cosine Annealing learning rate schedule
- Best model checkpointing based on Validation Dice score
- Generation of training curves plot in outputs/training_curves_consensus.png
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import get_split_datasets
from loss import CombinedBCEDiceLoss
from model import UNet

# Configuration
DEVICE = torch.device("cpu")
BATCH_SIZE = 4
EPOCHS = 18
LEARNING_RATE = 1e-3
TARGET_SIZE = (256, 256)
SEED = 42


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            preds = torch.sigmoid(logits) > 0.5
            targets = masks > 0.5

            inter = (preds & targets).sum().item()
            union = (preds | targets).sum().item()
            pred_count = preds.sum().item()
            tgt_count = targets.sum().item()

            dice = (2.0 * inter + 1e-7) / (pred_count + tgt_count + 1e-7)
            iou = (inter + 1e-7) / (union + 1e-7)

            total_dice += dice
            total_iou += iou

    count = len(loader)
    return {
        "loss": total_loss / count,
        "dice": total_dice / count,
        "iou": total_iou / count,
    }


def plot_training_history(history: Dict[str, List[float]], output_path: Path):
    """Save plots of training/validation loss and validation Dice score."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Loss plot
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, history["val_loss"], "s--", label="Val Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Combined Loss (BCE + Dice)", fontsize=11)
    ax1.set_title("Consensus Model Training & Validation Loss", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Dice & IoU plot
    ax2.plot(epochs, history["val_dice"], "^-", label="Val Dice Score", color="#2ca02c")
    ax2.plot(epochs, history["val_iou"], "d--", label="Val IoU", color="#9467bd")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Score (0.0 to 1.0)", fontsize=11)
    ax2.set_title("Validation Accuracy (Consensus T >= 4)", fontsize=13, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Training curves saved to {output_path}", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    # Set seeds
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 65, flush=True)
    print("KELP MONITORING: CONSENSUS MODEL TRAINING PIPELINE (T >= 4)", flush=True)
    print("=" * 65, flush=True)
    print(f"Device: {DEVICE} | Epochs: {EPOCHS} | Batch Size: {BATCH_SIZE} | Resolution: {TARGET_SIZE}", flush=True)

    # 1. Datasets & Loaders
    train_ds, val_ds, test_ds = get_split_datasets(
        splits_file=Path("data/splits_consensus.json"),
        data_dir=Path("data"),
        mask_subdir="masks_consensus",
        target_size=TARGET_SIZE,
    )
    print(f"Consensus split: Train = {len(train_ds)}, Val = {len(val_ds)}, Test = {len(test_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Model, Loss, Optimizer, Scheduler
    model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    criterion = CombinedBCEDiceLoss(bce_weight=0.4, pos_weight=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_val_dice = -1.0
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    best_model_path = models_dir / "kelp_unet_consensus_best.pth"
    final_model_path = models_dir / "kelp_unet_consensus.pth"

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
    }

    print("\nStarting consensus training loop...", flush=True)
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_metrics = evaluate_epoch(model, val_loader, criterion, DEVICE)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])

        is_best = val_metrics["dice"] > best_val_dice
        if is_best:
            best_val_dice = val_metrics["dice"]
            torch.save(model.state_dict(), best_model_path)
            torch.save(model.state_dict(), final_model_path)
            star = " [BEST]"
        else:
            star = ""

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f} {star}",
            flush=True
        )

    print("\nConsensus training completed successfully!", flush=True)
    print(f"Best Validation Dice Score: {best_val_dice:.4f}", flush=True)
    print(f"Saved best consensus model weights to {best_model_path}", flush=True)

    # 3. Save training curves and JSON log
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    plot_training_history(history, outputs_dir / "training_curves_consensus.png")

    with open(outputs_dir / "training_history_consensus.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
