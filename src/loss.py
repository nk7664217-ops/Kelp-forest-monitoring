"""
Loss functions for Kelp Forest Segmentation.

Standard Binary Cross Entropy alone often suffers from class imbalance in 
satellite imagery, where ocean water and land dominate the area and kelp fronds 
comprise under 10% of total pixels. Combining BCE with Dice Loss optimizes 
both pixel-level classification accuracy and geometric overlap.
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Computes the soft Dice loss: 1 - (2 * |X ∩ Y| + eps) / (|X| + |Y| + eps).
    Directly optimizes the Dice similarity coefficient metric.
    """

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)

        intersection = (probs_flat * targets_flat).sum()
        cardinality = probs_flat.sum() + targets_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice


class CombinedBCEDiceLoss(nn.Module):
    """
    Combined BCE with Logits and Dice Loss.
    loss = bce_weight * BCE + (1 - bce_weight) * DiceLoss
    """

    def __init__(self, bce_weight: float = 0.5, pos_weight: float = 2.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss
