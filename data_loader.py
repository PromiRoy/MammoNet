"""
=============================================
 Mammogram Data Loader
=============================================

Loads preprocessed mammogram images and masks
for model training and evaluation.

Assumes images have already been through
image_preprocessing.py and mergeMultiTumour.py.

Key design decisions:
    - Each sample is a (FULL, MASK) pair.
    - ONE pair per mammogram (not per mass).
    - For multi-tumour cases, we use the merged mask
      produced by mergeMultiTumour.py.
    - Train/test split uses the prefix already in the filename:
        Mass-Training_* → training set
        Mass-Test_*     → test set

Naming conventions (from preprocessing):
    FULL:           Mass-Training_P_00001_LEFT_CC_FULL___PRE.png
    Single mask:    Mass-Training_P_00001_LEFT_CC_MASK_1___PRE.png
    Merged mask:    Mass-Training_P_00001_LEFT_CC_MASK___PRE.png
    Base:           Mass-Training_P_00001_LEFT_CC

This file handles:
    - Pairing each FULL with its MASK by filename
    - Preferring merged masks over individual masks
    - Loading preprocessed .png files
    - Resizing to model input size (224x224)
    - Converting uint8 [0,255] to float [0,1]
    - Stacking grayscale to 3 channels (for VGG16 encoder)
    - Runtime data augmentation
    - Converting to PyTorch tensors

Project structure:
    config.yaml             → All hyperparameters
    extract_dcm.py          → Flattens nested .dcm files
    image_preprocessing.py  → Cleans raw .dcm mammograms
    mergeMultiTumour.py     → Merges multi-mass masks
    data_loader.py          → Loads preprocessed images (this file)
    model.py                → U-Net VGG16 architecture
    train.py                → Training loop
"""

import os
import re
import logging
import numpy as np
import cv2

import torch
from torch.utils.data import Dataset
from mergeMultiTumour import merge_masks
# ============================================================
#  LOGGING
# ============================================================
logger = logging.getLogger("data_loader")


# ============================================================
#  BUILD PAIRS — ONE PER MAMMOGRAM (MERGED MASKS PREFERRED)
# ============================================================


def build_pairs(full_dir, mask_dir, extension=".png"):
    """
    Matches each FULL image to a single MASK file.

    Supports two mask naming patterns:
        Merged:  Mass-Training_P_00001_LEFT_CC_MASK___PRE.png
        Single:  Mass-Training_P_00001_LEFT_CC_MASK_1___PRE.png

    For each mammogram (unique base like P_00001_LEFT_CC):
        - If a merged mask exists, use it.
        - Otherwise, use the individual mask (MASK_1).
        - Individual masks (MASK_2, MASK_3, ...) are skipped
          when a merged mask is available.

    This produces ONE pair per mammogram.

    Parameters
    ----------
    full_dir : str
        Directory containing preprocessed FULL images.
    mask_dir : str
        Directory containing preprocessed MASK images
        (both merged and individual).
    extension : str
        File extension (e.g., ".png").

    Returns
    -------
    pairs : list of (str, str)
        List of (full_path, mask_path) tuples.
        One pair per mammogram.
    """
    full_files = set(os.listdir(full_dir))
    mask_files = sorted([
        f for f in os.listdir(mask_dir)
        if f.endswith(extension) and "MASK" in f
    ])

    # ----------------------------------------------------------
    #  Group masks by base identifier.
    #  Base = everything before _MASK (e.g. Mass-Training_P_00001_LEFT_CC)
    # ----------------------------------------------------------
    # Regex captures:
    #   group 1: base  (e.g. Mass-Training_P_00001_LEFT_CC)
    #   group 2: suffix after _MASK (empty for merged, "_1" for individual)
    mask_pattern = re.compile(
        r"^(.+?)_MASK(_\d+)?___PRE" + re.escape(extension) + r"$"
    )

    # Dict: base → {"merged": filename, "individual": [filenames]}
    base_to_masks = {}

    for mf in mask_files:
        m = mask_pattern.match(mf)
        if not m:
            logger.warning(f"Mask filename did not match pattern: {mf}")
            continue

        base = m.group(1)
        suffix = m.group(2)  # None for merged, "_1"/​"_2" for individual

        if base not in base_to_masks:
            base_to_masks[base] = {"merged": None, "individual": []}

        if suffix is None:
            # Merged mask (no number suffix)
            base_to_masks[base]["merged"] = mf
        else:
            base_to_masks[base]["individual"].append(mf)

    # ----------------------------------------------------------
    #  Build pairs: one per base, prefer merged mask.
    # ----------------------------------------------------------
    pairs = []
    missing_full = 0
    used_merged = 0
    used_individual = 0

    for base, masks in sorted(base_to_masks.items()):
        # Determine which mask to use.
        if masks["merged"] is not None:
            chosen_mask = masks["merged"]
            used_merged += 1
        elif len(masks["individual"]) > 0:
            # No merged mask — use the first individual mask.
            chosen_mask = sorted(masks["individual"])[0]
            used_individual += 1
        else:
            continue

        # Find the matching FULL image.
        full_file = base + "_FULL___PRE" + extension

        if full_file in full_files:
            full_path = os.path.join(full_dir, full_file)
            mask_path = os.path.join(mask_dir, chosen_mask)
            pairs.append((full_path, mask_path))
        else:
            missing_full += 1
            logger.warning(
                f"No FULL for base: {base} "
                f"(expected {full_file})"
            )

    logger.info(
        f"Built {len(pairs)} pairs: "
        f"{used_merged} merged masks, "
        f"{used_individual} individual masks, "
        f"{missing_full} missing FULLs"
    )

    return pairs


# ============================================================
#  DATASET CLASS
# ============================================================


class MammogramDataset(Dataset):
    """
    PyTorch Dataset for loading preprocessed mammograms
    and their corresponding ROI masks.

    Each sample is one (FULL, MASK) pair — one per mammogram.

    Parameters
    ----------
    pairs : list of (str, str)
        List of (full_path, mask_path) from build_pairs().
    target_size : int
        Size to resize images to (square). Default 224.
    augment : bool
        Whether to apply data augmentation.
    brightness_delta : float
        Maximum brightness change for augmentation.
    """

    def __init__(
        self,
        pairs,
        target_size=224,
        augment=False,
        brightness_delta=0.1,
    ):
        self.pairs = pairs
        self.target_size = (target_size, target_size)
        self.augment = augment
        self.brightness_delta = brightness_delta

        logger.info(
            f"Dataset created: {len(self.pairs)} pairs, "
            f"augment={augment}"
        )

    def __len__(self):
        """Returns total number of samples."""
        return len(self.pairs)

    def __getitem__(self, idx):
        """
        Loads one preprocessed mammogram + mask pair.

        Parameters
        ----------
        idx : int
            Index of the sample.

        Returns
        -------
        full_img : torch.Tensor
            Shape: (3, H, W) — 3 channels for VGG16.
        mask_img : torch.Tensor
            Shape: (1, H, W) — binary segmentation target.
        """
        full_path, mask_path = self.pairs[idx]

        # --------------------------------------------------
        #  Load images as grayscale.
        # --------------------------------------------------
        img = cv2.imread(full_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # --------------------------------------------------
        #  Resize to model input size.
        # --------------------------------------------------
        img = cv2.resize(img, self.target_size)
        mask = cv2.resize(
            mask, self.target_size,
            interpolation=cv2.INTER_NEAREST,  # Keep mask binary.
        )

        # --------------------------------------------------
        #  Convert to float [0, 1].
        # --------------------------------------------------
        full_img = img.astype(np.float32) / 255.0
        mask_img = mask.astype(np.float32) / 255.0

        # --------------------------------------------------
        #  Stack grayscale to 3 channels (VGG16 expects RGB).
        #  Shape: (H, W) → (H, W, 3)
        # --------------------------------------------------
        full_img = np.stack(
            [full_img, full_img, full_img], axis=-1
        )

        # Mask stays single channel.
        # Shape: (H, W) → (H, W, 1)
        mask_img = np.expand_dims(mask_img, axis=-1)

        # --------------------------------------------------
        #  Data augmentation (training only).
        # --------------------------------------------------
        if self.augment:
            # Random horizontal flip.
            if np.random.random() > 0.5:
                full_img = np.fliplr(full_img).copy()
                mask_img = np.fliplr(mask_img).copy()

            # Random vertical flip.
            #if np.random.random() > 0.5:
                #full_img = np.flipud(full_img).copy()
                #mask_img = np.flipud(mask_img).copy()

            # Random brightness (mammogram only, not mask).
            delta = np.random.uniform(
                -self.brightness_delta, self.brightness_delta
            )
            full_img = np.clip(full_img + delta, 0.0, 1.0)

        # --------------------------------------------------
        #  Convert to PyTorch tensors.
        #  NumPy (H, W, C) → PyTorch (C, H, W)
        # --------------------------------------------------
        full_img = torch.tensor(
            full_img.transpose(2, 0, 1), dtype=torch.float32
        )
        mask_img = torch.tensor(
            mask_img.transpose(2, 0, 1), dtype=torch.float32
        )

        return full_img, mask_img


# ============================================================
#  CONVENIENCE: CREATE TRAIN AND TEST DATASETS
# ============================================================
# ============================================================
#  PATIENT-LEVEL TRAIN/VAL SPLIT
# ============================================================

def extract_patient_id(mask_path):
    basename = os.path.basename(mask_path)
    match = re.search(r'(P_\d+)', basename)
    if match:
        return match.group(1)
    return basename

def split_by_patient(pairs, val_fraction=0.2, seed=42):
    patient_to_pairs = {}
    for full_path, mask_path in pairs:
        patient_id = extract_patient_id(mask_path)
        if patient_id not in patient_to_pairs:
            patient_to_pairs[patient_id] = []
        patient_to_pairs[patient_id].append((full_path, mask_path))
    
    patient_ids = sorted(patient_to_pairs.keys())
    rng = np.random.RandomState(seed)
    rng.shuffle(patient_ids)
    
    n_val = max(1, int(len(patient_ids) * val_fraction))
    val_ids = set(patient_ids[:n_val])
    
    train_pairs = []
    val_pairs = []
    for pid in sorted(patient_to_pairs.keys()):
        if pid in val_ids:
            val_pairs.extend(patient_to_pairs[pid])
        else:
            train_pairs.extend(patient_to_pairs[pid])
    
    return train_pairs, val_pairs

def create_datasets(config):
    """
    Creates training and test datasets from the preprocessed
    images using the Mass-Training/Mass-Test prefix split.

    Parameters
    ----------
    config : dict
        Full config dictionary (from config.yaml).

    Returns
    -------
    train_dataset : MammogramDataset
    test_dataset : MammogramDataset
    """
    full_dir = config["preprocessing"]["output_full_dir"]
    mask_dir = config["preprocessing"]["output_mask_dir"]
    extension = config["preprocessing"]["output_format"]
    target_size = config["load_image"]["target_size"]
    brightness = config["imgAugment"]["brightness_delta"]
    
    # Merge multi-tumour masks (if not already merged).
    print("Checking for multi-tumour masks to merge...")###############
    merge_masks(mask_dir, extension)###################################
    print()

    # Build all pairs (one per mammogram).
    all_pairs = build_pairs(full_dir, mask_dir, extension)

    

    # Split by prefix in the filename.
    training_pairs = [
        (f, m) for f, m in all_pairs
        if "Mass-Training_" in os.path.basename(m)
    ]
    test_pairs = [
        (f, m) for f, m in all_pairs
        if "Mass-Test_" in os.path.basename(m)
    ]

    # Split training into train + validation (patient-level)
    seed = config.get("seed", 42)
    train_pairs, val_pairs = split_by_patient(training_pairs, val_fraction=0.2, seed=seed)

    print(f"Training pairs:   {len(train_pairs)}")
    print(f"Validation pairs: {len(val_pairs)}")
    print(f"Test pairs:       {len(test_pairs)}")
    print(f"Total pairs:      {len(all_pairs)}")

    train_dataset = MammogramDataset(
        pairs=train_pairs,
        target_size=target_size,
        augment=True,
        brightness_delta=brightness,
    )

    val_dataset = MammogramDataset(
        pairs=val_pairs,
        target_size=target_size,
        augment=False,
    )

    test_dataset = MammogramDataset(
        pairs=test_pairs,
        target_size=target_size,
        augment=False,
    )

    return train_dataset, val_dataset, test_dataset