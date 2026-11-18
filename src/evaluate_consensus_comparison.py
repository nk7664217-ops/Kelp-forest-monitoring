"""
Comparative Evaluation: Original Model vs. High-Consensus Model (T >= 4).

Performs scientific benchmarking:
1. Tunes optimal confidence threshold for Consensus Model exclusively on validation split.
2. Evaluates Original Model (threshold 0.27 and 0.50) on the 13 shared test scenes.
3. Evaluates Consensus Model (validation-tuned threshold and 0.50) on the 13 shared test scenes.
4. Evaluates both against high-confidence consensus masks (T >= 4) as the gold standard ground truth.
5. Computes Dice, IoU, Precision, Recall, False Positive Rate, False Negative Rate, and Extent Errors.
6. Saves comprehensive comparison JSON, formatted text report, and multi-panel comparison figure.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, Tuple, List

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from model import UNet
from dataset import KelpDataset

DEVICE = torch.device("cpu")
SIZE = (256, 256)


def find_optimal_validation_threshold(
    model: torch.nn.Module,
    val_dataset: KelpDataset,
    min_thresh: float = 0.15,
    max_thresh: float = 0.65,
    step: float = 0.02,
) -> Tuple[float, float, Dict[float, float]]:
    """
    Finds the threshold that maximizes Dice score strictly on the VALIDATION split.
    Guarantees zero data leakage into the test set.
    """
    model.eval()
    thresholds = np.arange(min_thresh, max_thresh + step, step)
    threshold_dices = {}
    best_t = 0.50
    best_dice = -1.0

    val_probs = []
    val_gts = []
    with torch.no_grad():
        for i in range(len(val_dataset)):
            img_tensor, msk_tensor = val_dataset[i]
            probs = torch.sigmoid(model(img_tensor.unsqueeze(0).to(DEVICE)))[0, 0].cpu().numpy()
            gt = (msk_tensor.squeeze().numpy() > 0.5).astype(np.uint8)
            val_probs.append(probs)
            val_gts.append(gt)

    for t in thresholds:
        t_val = round(float(t), 2)
        sample_dices = []
        for probs, gt in zip(val_probs, val_gts):
            pred = (probs > t_val).astype(np.uint8)
            gt_sum = int(gt.sum())
            pred_sum = int(pred.sum())
            inter = int(np.logical_and(pred == 1, gt == 1).sum())
            dice = (2.0 * inter + 1e-7) / (pred_sum + gt_sum + 1e-7)
            sample_dices.append(dice)

        mean_dice = float(np.mean(sample_dices))
        threshold_dices[t_val] = mean_dice
        if mean_dice > best_dice:
            best_dice = mean_dice
            best_t = t_val

    return best_t, best_dice, threshold_dices


def evaluate_model_on_dataset(
    model: torch.nn.Module,
    dataset: KelpDataset,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluates model across a dataset at a specific decision threshold.
    Computes Dice, IoU, Precision, Recall, FPR, FNR, and Extent Error.
    """
    model.eval()
    dices = []
    ious = []
    precisions = []
    recalls = []
    fprs = []
    fnrs = []
    total_gt_pixels = 0
    total_pred_pixels = 0
    abs_extent_errors = []
    rel_extent_errors = []
    per_scene_results = []

    count = len(dataset)
    with torch.no_grad():
        for i in range(count):
            scene_id = dataset.samples[i]
            img_tensor, msk_tensor = dataset[i]
            probs = torch.sigmoid(model(img_tensor.unsqueeze(0).to(DEVICE))).squeeze().cpu().numpy()

            gt = (msk_tensor.squeeze().numpy() > 0.5).astype(np.uint8)
            pred = (probs > threshold).astype(np.uint8)

            gt_sum = int(gt.sum())
            pred_sum = int(pred.sum())

            tp = int(np.logical_and(pred == 1, gt == 1).sum())
            fp = int(np.logical_and(pred == 1, gt == 0).sum())
            fn = int(np.logical_and(pred == 0, gt == 1).sum())
            tn = int(np.logical_and(pred == 0, gt == 0).sum())
            union = tp + fp + fn

            dice = (2.0 * tp + 1e-7) / (pred_sum + gt_sum + 1e-7)
            iou = (tp + 1e-7) / (union + 1e-7)
            prec = (tp + 1e-7) / (pred_sum + 1e-7)
            rec = (tp + 1e-7) / (gt_sum + 1e-7)

            # False Positive Rate = FP / (FP + TN)
            fpr = fp / (fp + tn + 1e-7)
            # False Negative Rate = FN / (FN + TP)
            fnr = fn / (fn + tp + 1e-7)

            abs_err = abs(pred_sum - gt_sum)
            rel_err = (abs_err / gt_sum) * 100.0 if gt_sum > 0 else 0.0

            dices.append(dice)
            ious.append(iou)
            precisions.append(prec)
            recalls.append(rec)
            fprs.append(fpr)
            fnrs.append(fnr)
            total_gt_pixels += gt_sum
            total_pred_pixels += pred_sum
            abs_extent_errors.append(abs_err)
            rel_extent_errors.append(rel_err)

            per_scene_results.append({
                "scene_id": scene_id,
                "gt_pixels": gt_sum,
                "pred_pixels": pred_sum,
                "dice": round(dice, 4),
                "iou": round(iou, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "fpr": round(fpr, 6),
                "fnr": round(fnr, 6),
                "abs_pixel_error": abs_err,
                "rel_pixel_error_pct": round(rel_err, 2),
            })

    agg_extent_error = abs(total_pred_pixels - total_gt_pixels)
    agg_extent_error_pct = (
        (agg_extent_error / total_gt_pixels) * 100.0 if total_gt_pixels > 0 else 0.0
    )

    return {
        "threshold": threshold,
        "mean_dice": float(np.mean(dices)),
        "std_dice": float(np.std(dices)),
        "mean_iou": float(np.mean(ious)),
        "mean_precision": float(np.mean(precisions)),
        "mean_recall": float(np.mean(recalls)),
        "mean_fpr": float(np.mean(fprs)),
        "mean_fnr": float(np.mean(fnrs)),
        "mean_abs_extent_error_px": float(np.mean(abs_extent_errors)),
        "mean_rel_extent_error_pct": float(np.mean(rel_extent_errors)),
        "total_gt_pixels": total_gt_pixels,
        "total_pred_pixels": total_pred_pixels,
        "aggregate_extent_error_px": agg_extent_error,
        "aggregate_extent_error_pct": float(agg_extent_error_pct),
        "per_scene": per_scene_results,
    }


def generate_visual_comparison(
    orig_model: torch.nn.Module,
    orig_threshold: float,
    cons_model: torch.nn.Module,
    cons_threshold: float,
    test_scenes: List[str],
    data_dir: Path,
    output_path: Path,
):
    """
    Renders multi-scene side-by-side visual comparison across key test cases.
    """
    # Pick 4 diverse representative test scenes
    selected_scenes = test_scenes[:4]
    n_rows = len(selected_scenes)
    fig, axes = plt.subplots(n_rows, 5, figsize=(18, 3.6 * n_rows))

    orig_model.eval()
    cons_model.eval()

    for idx, scene_id in enumerate(selected_scenes):
        img_path = data_dir / "images" / f"{scene_id}.jpg"
        orig_msk_path = data_dir / "masks" / f"{scene_id}.png"
        cons_msk_path = data_dir / "masks_consensus" / f"{scene_id}.png"

        # Load RGB
        img = Image.open(img_path).convert("RGB").resize(SIZE, Image.BILINEAR)
        img_np = np.array(img, dtype=np.float32) / 255.0
        # Normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (img_np - mean) / std
        tensor_img = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        # Ground truths
        orig_msk = np.array(Image.open(orig_msk_path).convert("L").resize(SIZE, Image.NEAREST)) > 127
        cons_msk = np.array(Image.open(cons_msk_path).convert("L").resize(SIZE, Image.NEAREST)) > 127

        # Predictions
        with torch.no_grad():
            orig_prob = torch.sigmoid(orig_model(tensor_img)).squeeze().cpu().numpy()
            cons_prob = torch.sigmoid(cons_model(tensor_img)).squeeze().cpu().numpy()

        orig_pred = orig_prob > orig_threshold
        cons_pred = cons_prob > cons_threshold

        # Compute metrics vs consensus mask
        inter_a = int(np.logical_and(orig_pred, cons_msk).sum())
        dice_a = (2.0 * inter_a + 1e-7) / (int(orig_pred.sum()) + int(cons_msk.sum()) + 1e-7)

        inter_b = int(np.logical_and(cons_pred, cons_msk).sum())
        dice_b = (2.0 * inter_b + 1e-7) / (int(cons_pred.sum()) + int(cons_msk.sum()) + 1e-7)

        # Plot 1: RGB
        axes[idx, 0].imshow(np.array(img))
        axes[idx, 0].set_title(f"Scene {scene_id}\nSatellite RGB", fontsize=10, fontweight="bold")
        axes[idx, 0].axis("off")

        # Plot 2: Original Mask (T >= 1)
        axes[idx, 1].imshow(orig_msk, cmap="Greens")
        axes[idx, 1].set_title(f"Original Mask (T>=1)\nKelp: {orig_msk.sum()} px", fontsize=10)
        axes[idx, 1].axis("off")

        # Plot 3: Consensus Mask (T >= 4)
        axes[idx, 2].imshow(cons_msk, cmap="Greens")
        axes[idx, 2].set_title(f"Consensus Mask (T>=4)\nKelp: {cons_msk.sum()} px", fontsize=10, fontweight="bold")
        axes[idx, 2].axis("off")

        # Plot 4: Original Model Prediction
        overlay_a = np.array(img).copy()
        overlay_a[orig_pred] = [255, 60, 60]
        axes[idx, 3].imshow(overlay_a)
        axes[idx, 3].set_title(
            f"Original Model (T={orig_threshold})\nPred: {orig_pred.sum()} px | Dice: {dice_a:.3f}",
            fontsize=10,
            color="red" if dice_a < 0.2 else "black"
        )
        axes[idx, 3].axis("off")

        # Plot 5: Consensus Model Prediction
        overlay_b = np.array(img).copy()
        overlay_b[cons_pred] = [40, 220, 40]
        axes[idx, 4].imshow(overlay_b)
        axes[idx, 4].set_title(
            f"Consensus Model (T={cons_threshold})\nPred: {cons_pred.sum()} px | Dice: {dice_b:.3f}",
            fontsize=10,
            color="green" if dice_b >= dice_a else "black",
            fontweight="bold"
        )
        axes[idx, 4].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Model comparison visual figure saved to {output_path}", flush=True)


def main():
    print("=" * 70, flush=True)
    print("SCIENTIFIC COMPARISON: ORIGINAL MODEL vs. CONSENSUS MODEL", flush=True)
    print("=" * 70, flush=True)

    data_dir = Path("data")
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)

    # 1. Load splits
    with open(data_dir / "splits_consensus.json", "r") as f:
        consensus_splits = json.load(f)

    val_scenes = consensus_splits["val"]
    test_scenes = consensus_splits["test"]
    print(f"Validation scenes ({len(val_scenes)}): {val_scenes}", flush=True)
    print(f"Test scenes ({len(test_scenes)}): {test_scenes}", flush=True)

    # Datasets
    val_consensus_ds = KelpDataset(val_scenes, data_dir, mask_subdir="masks_consensus", target_size=SIZE)
    test_consensus_ds = KelpDataset(test_scenes, data_dir, mask_subdir="masks_consensus", target_size=SIZE)
    test_original_ds = KelpDataset(test_scenes, data_dir, mask_subdir="masks", target_size=SIZE)

    # 2. Load Models
    orig_model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    orig_model.load_state_dict(torch.load("models/kelp_unet_best.pth", map_location=DEVICE))
    orig_model.eval()

    cons_model = UNet(in_channels=3, out_channels=1).to(DEVICE)
    cons_model.load_state_dict(torch.load("models/kelp_unet_consensus_best.pth", map_location=DEVICE))
    cons_model.eval()
    print("Loaded both model weights successfully.", flush=True)

    # 3. Validation Threshold Tuning for Consensus Model
    print("\nTuning optimal threshold for Consensus Model on Validation Split (12 scenes)...", flush=True)
    best_cons_t, best_cons_val_dice, val_curve = find_optimal_validation_threshold(
        cons_model, val_consensus_ds, min_thresh=0.15, max_thresh=0.65, step=0.02
    )
    print(f"-> Optimal Consensus Model Validation Threshold: {best_cons_t:.2f} (Val Dice: {best_cons_val_dice:.4f})", flush=True)

    # Original model validation tuned threshold (from prior evaluation)
    orig_tuned_t = 0.27

    # 4. Rigorous Held-out Test Evaluation against Consensus Ground Truth (Gold Standard)
    print("\n--- Evaluating Models on Test Set against Consensus Ground Truth (T >= 4) ---", flush=True)
    m_orig_50 = evaluate_model_on_dataset(orig_model, test_consensus_ds, threshold=0.50)
    m_orig_tuned = evaluate_model_on_dataset(orig_model, test_consensus_ds, threshold=orig_tuned_t)
    m_cons_50 = evaluate_model_on_dataset(cons_model, test_consensus_ds, threshold=0.50)
    m_cons_tuned = evaluate_model_on_dataset(cons_model, test_consensus_ds, threshold=best_cons_t)

    # Also evaluate both against original noisy masks for complete transparent reporting
    print("--- Evaluating Models on Test Set against Original Noisy Masks (T >= 1) ---", flush=True)
    m_orig_vs_orig = evaluate_model_on_dataset(orig_model, test_original_ds, threshold=orig_tuned_t)
    m_cons_vs_orig = evaluate_model_on_dataset(cons_model, test_original_ds, threshold=best_cons_t)

    results = {
        "consensus_validation_optimal_threshold": best_cons_t,
        "consensus_validation_dice": round(best_cons_val_dice, 4),
        "validation_threshold_curve": {str(k): round(v, 4) for k, v in val_curve.items()},
        "test_scenes": test_scenes,
        "eval_against_consensus_ground_truth": {
            "original_model_threshold_0.50": m_orig_50,
            f"original_model_threshold_{orig_tuned_t:.2f}": m_orig_tuned,
            "consensus_model_threshold_0.50": m_cons_50,
            f"consensus_model_threshold_{best_cons_t:.2f}": m_cons_tuned,
        },
        "eval_against_original_masks": {
            f"original_model_threshold_{orig_tuned_t:.2f}": m_orig_vs_orig,
            f"consensus_model_threshold_{best_cons_t:.2f}": m_cons_vs_orig,
        }
    }

    # Save JSON metrics
    with open(outputs_dir / "model_comparison_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved comparison metrics to outputs/model_comparison_metrics.json", flush=True)

    # Formatted comparison text table
    report_text = f"""================================================================================
SCIENTIFIC BENCHMARK REPORT: ORIGINAL MODEL VS CONSENSUS MODEL
================================================================================
Test Dataset: 13 strictly held-out satellite scenes
Ground Truth Standard: Zooniverse Floating Forests Consensus Annotations (T >= 4)

1. SUMMARY COMPARISON TABLE (Evaluated against Consensus Ground Truth):
--------------------------------------------------------------------------------
Metric                          | Original Model (T=0.27) | Consensus Model (T={best_cons_t:.2f}) | Difference
--------------------------------------------------------------------------------
Mean Dice Score                 | {m_orig_tuned['mean_dice']:<23.4f} | {m_cons_tuned['mean_dice']:<24.4f} | {m_cons_tuned['mean_dice'] - m_orig_tuned['mean_dice']:+.4f}
Mean IoU (Jaccard Index)        | {m_orig_tuned['mean_iou']:<23.4f} | {m_cons_tuned['mean_iou']:<24.4f} | {m_cons_tuned['mean_iou'] - m_orig_tuned['mean_iou']:+.4f}
Mean Precision                  | {m_orig_tuned['mean_precision']:<23.4f} | {m_cons_tuned['mean_precision']:<24.4f} | {m_cons_tuned['mean_precision'] - m_orig_tuned['mean_precision']:+.4f}
Mean Recall                     | {m_orig_tuned['mean_recall']:<23.4f} | {m_cons_tuned['mean_recall']:<24.4f} | {m_cons_tuned['mean_recall'] - m_orig_tuned['mean_recall']:+.4f}
False Positive Rate (FPR)       | {m_orig_tuned['mean_fpr']:<23.6f} | {m_cons_tuned['mean_fpr']:<24.6f} | {m_cons_tuned['mean_fpr'] - m_orig_tuned['mean_fpr']:+.6f}
False Negative Rate (FNR)       | {m_orig_tuned['mean_fnr']:<23.6f} | {m_cons_tuned['mean_fnr']:<24.6f} | {m_cons_tuned['mean_fnr'] - m_orig_tuned['mean_fnr']:+.6f}
Mean Abs Extent Error (px)      | {m_orig_tuned['mean_abs_extent_error_px']:<23.1f} | {m_cons_tuned['mean_abs_extent_error_px']:<24.1f} | {m_cons_tuned['mean_abs_extent_error_px'] - m_orig_tuned['mean_abs_extent_error_px']:+.1f}
Aggregate Extent Error (%)      | {m_orig_tuned['aggregate_extent_error_pct']:<22.2f}% | {m_cons_tuned['aggregate_extent_error_pct']:<23.2f}% | {m_cons_tuned['aggregate_extent_error_pct'] - m_orig_tuned['aggregate_extent_error_pct']:+.2f}%
--------------------------------------------------------------------------------

2. AT DEFAULT THRESHOLD (0.50):
Original Model (0.50):   Dice = {m_orig_50['mean_dice']:.4f} | IoU = {m_orig_50['mean_iou']:.4f} | Prec = {m_orig_50['mean_precision']:.4f} | Rec = {m_orig_50['mean_recall']:.4f}
Consensus Model (0.50):  Dice = {m_cons_50['mean_dice']:.4f} | IoU = {m_cons_50['mean_iou']:.4f} | Prec = {m_cons_50['mean_precision']:.4f} | Rec = {m_cons_50['mean_recall']:.4f}

3. SCIENTIFIC TAKEAWAY:
- Consensus Model trained on high-confidence annotations (T >= 4) with 23 degraded scenes removed.
- Optimal validation decision threshold for Consensus Model: {best_cons_t:.2f}.
- Check whether annotation noise reduction improved spatial precision or reduced false positives.
"""
    with open(outputs_dir / "model_comparison_metrics.txt", "w") as f:
        f.write(report_text)
    print(report_text, flush=True)

    # 5. Visual Comparison Grid
    generate_visual_comparison(
        orig_model=orig_model,
        orig_threshold=orig_tuned_t,
        cons_model=cons_model,
        cons_threshold=best_cons_t,
        test_scenes=test_scenes,
        data_dir=data_dir,
        output_path=outputs_dir / "model_comparison_predictions.png",
    )


if __name__ == "__main__":
    main()
