"""
Dataset and DataLoader utilities for Kelp Forest Satellite Imagery.

Supports loading:
- Original masks (data/masks/) with data/splits.json
- Consensus masks (data/masks_consensus/) with data/splits_consensus.json
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class KelpDataset(Dataset):
    """
    PyTorch Dataset for Kelp Forest segmentation.

    Args:
        image_ids: List of subject stem names (e.g. 'AKP00004zp').
        data_dir: Base directory containing 'images' and mask subdirectories.
        mask_subdir: Subdirectory name for masks (e.g. 'masks' or 'masks_consensus').
        target_size: (height, width) tuple to resize images and masks to.
        augment: Whether to apply random flips and 90-degree rotations.
    """

    def __init__(
        self,
        image_ids: List[str],
        data_dir: Path = Path("data"),
        mask_subdir: str = "masks",
        target_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.mask_dir = self.data_dir / mask_subdir
        self.target_size = target_size
        self.augment = augment

        # Ensure all requested files exist
        self.samples = [
            stem for stem in image_ids
            if (self.image_dir / f"{stem}.jpg").exists()
            and (self.mask_dir / f"{stem}.png").exists()
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.samples[idx]
        img_path = self.image_dir / f"{stem}.jpg"
        mask_path = self.mask_dir / f"{stem}.png"

        # Load RGB image and grayscale binary mask
        with Image.open(img_path) as img:
            img = img.convert("RGB").resize(self.target_size, Image.BILINEAR)
            img_arr = np.array(img, dtype=np.float32) / 255.0

        with Image.open(mask_path) as msk:
            msk = msk.convert("L").resize(self.target_size, Image.NEAREST)
            msk_arr = (np.array(msk, dtype=np.float32) > 127.0).astype(np.float32)

        # Augmentation for nadir satellite views
        if self.augment:
            if np.random.rand() > 0.5:
                img_arr = np.fliplr(img_arr)
                msk_arr = np.fliplr(msk_arr)
            if np.random.rand() > 0.5:
                img_arr = np.flipud(img_arr)
                msk_arr = np.flipud(msk_arr)
            k = np.random.choice([0, 1, 2, 3])
            if k > 0:
                img_arr = np.rot90(img_arr, k)
                msk_arr = np.rot90(msk_arr, k)

        # Convert to PyTorch tensors: [C, H, W]
        img_tensor = torch.tensor(img_arr.copy(), dtype=torch.float32).permute(2, 0, 1)
        msk_tensor = torch.tensor(msk_arr.copy(), dtype=torch.float32).unsqueeze(0)

        return img_tensor, msk_tensor


def get_split_datasets(
    splits_file: Path = Path("data/splits.json"),
    data_dir: Path = Path("data"),
    mask_subdir: str = "masks",
    target_size: Tuple[int, int] = (256, 256),
) -> Tuple[KelpDataset, KelpDataset, KelpDataset]:
    """
    Load fixed train, validation, and test datasets.
    """
    with open(splits_file, "r") as f:
        splits = json.load(f)

    train_ds = KelpDataset(splits["train"], data_dir, mask_subdir, target_size, augment=True)
    val_ds = KelpDataset(splits["val"], data_dir, mask_subdir, target_size, augment=False)
    test_ds = KelpDataset(splits["test"], data_dir, mask_subdir, target_size, augment=False)

    return train_ds, val_ds, test_ds
