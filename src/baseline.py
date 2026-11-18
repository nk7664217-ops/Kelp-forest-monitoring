"""
Classical Remote Sensing / Computer Vision Baseline for Kelp Detection.

Scientific Context & Spectral Band Explanation:
-----------------------------------------------
In peer-reviewed remote sensing studies using raw Landsat satellite data 
(e.g., Cavanaugh et al., 2011; Bell et al., 2015; Byrnes et al., 2016), kelp extent 
is traditionally detected using multispectral vegetation indices such as:
    NDVI = (NIR - Red) / (NIR + Red)
Water strongly absorbs near-infrared (NIR) wavelengths (Band 4 in Landsat 5/7, 
Band 5 in Landsat 8), while floating giant kelp fronds reflect strongly in NIR. 
This provides a sharp spectral contrast between kelp canopies and ocean water.

DATASET LIMITATION:
In the Zooniverse Floating Forests project, satellite tiles are prepared as 3-channel 
(RGB) JPEG images to allow citizen science volunteers to easily identify and 
circle kelp beds in their web browsers. Consequently, the original multispectral 
NIR and SWIR bands are NOT present in these subject images.

To provide a rigorous, fair baseline on the available RGB imagery, this module 
implements a classical computer vision / color-thresholding approach:
1. Land/Water Separation: Masks out high-reflectance terrestrial terrain and cloud cover.
2. In-Water Contrast Thresholding: Detects surface kelp canopies by identifying 
   pixels in the water whose brightness and green/red contrast exceed the deep-water 
   absorbance background.
"""

from typing import Dict, Tuple
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


def classical_kelp_baseline(
    image_rgb: np.ndarray,
    threshold_pct: float = 88.0
) -> np.ndarray:
    """
    Segment kelp from an RGB satellite tile using classical coastal thresholding.

    Args:
        image_rgb: RGB image array of shape (H, W, 3) with values in [0, 255] or [0.0, 1.0].
        threshold_pct: Percentile threshold for kelp reflectance in water.

    Returns:
        Binary mask of shape (H, W) where 1 indicates kelp and 0 indicates water/land.
    """
    if image_rgb.dtype == np.float32 or image_rgb.dtype == np.float64:
        img_255 = (np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        img_255 = image_rgb.astype(np.uint8)

    r = img_255[:, :, 0]
    g = img_255[:, :, 1]
    b = img_255[:, :, 2]

    # Grayscale / intensity
    gray = cv2.cvtColor(img_255, cv2.COLOR_RGB2GRAY)

    # Water mask: Land has high red and green values; ocean is relatively dark.
    # In these coastal scenes, water typically has red < 95 and green < 110.
    water_mask = (r < 95) & (g < 110)

    kelp_mask = np.zeros_like(gray, dtype=np.uint8)

    if np.any(water_mask):
        water_intensities = gray[water_mask]
        # Kelp has higher reflectance than surrounding deep ocean water
        threshold_val = np.percentile(water_intensities, threshold_pct)
        kelp_mask[(water_mask) & (gray > threshold_val)] = 1

    return kelp_mask


def evaluate_baseline_on_dataset(
    dataset: Dataset,
    threshold_pct: float = 88.0
) -> Dict[str, float]:
    """
    Evaluate the classical baseline method across a PyTorch dataset.
    Computes Dice, IoU, Precision, Recall, and Extent Error metrics.
    """
    total_dice = 0.0
    total_iou = 0.0
    total_precision = 0.0
    total_recall = 0.0
    total_gt_area = 0.0
    total_pred_area = 0.0
    absolute_extent_errors = []
    relative_extent_errors = []

    count = len(dataset)
    for i in range(count):
        img_tensor, msk_tensor = dataset[i]
        # Tensor is [3, H, W] in [0, 1]
        img_np = img_tensor.permute(1, 2, 0).numpy()
        gt_mask = (msk_tensor.squeeze().numpy() > 0.5).astype(np.uint8)

        pred_mask = classical_kelp_baseline(img_np, threshold_pct=threshold_pct)

        gt_count = int(gt_mask.sum())
        pred_count = int(pred_mask.sum())

        inter = int(np.logical_and(pred_mask == 1, gt_mask == 1).sum())
        union = int(np.logical_or(pred_mask == 1, gt_mask == 1).sum())

        dice = (2.0 * inter + 1e-7) / (pred_count + gt_count + 1e-7)
        iou = (inter + 1e-7) / (union + 1e-7)

        prec = (inter + 1e-7) / (pred_count + 1e-7)
        rec = (inter + 1e-7) / (gt_count + 1e-7)

        total_dice += dice
        total_iou += iou
        total_precision += prec
        total_recall += rec

        total_gt_area += gt_count
        total_pred_area += pred_count

        abs_err = abs(pred_count - gt_count)
        rel_err = abs_err / (gt_count + 1e-7)
        absolute_extent_errors.append(abs_err)
        relative_extent_errors.append(rel_err)

    return {
        "dice": total_dice / count,
        "iou": total_iou / count,
        "precision": total_precision / count,
        "recall": total_recall / count,
        "mean_absolute_extent_error_pixels": float(np.mean(absolute_extent_errors)),
        "mean_relative_extent_error_percent": float(np.mean(relative_extent_errors) * 100.0),
        "total_ground_truth_pixels": int(total_gt_area),
        "total_predicted_pixels": int(total_pred_area),
    }
