"""
=============================================
 Merge Multi-Tumour Masks
=============================================

Merges multiple preprocessed masks into one per mammogram.

Input:  Mass-Training_P_01656_LEFT_MLO_MASK_1___PRE.png
        Mass-Training_P_01656_LEFT_MLO_MASK_2___PRE.png
        Mass-Training_P_01656_LEFT_MLO_MASK_3___PRE.png

Output: Mass-Training_P_01656_LEFT_MLO_MASK___PRE.png
        (all three OR-ed together)

Run AFTER image_preprocessing.py, BEFORE data_loader.py.

Usage:
    python mergeMultiTumour.py --mask_dir /path/to/preprocessed/mask

Project structure:
    config.yaml             → All hyperparameters
    extract_dcm.py          → Flattens nested .dcm files
    image_preprocessing.py  → Cleans raw .dcm mammograms
    mergeMultiTumour.py     → Merges multi-mass masks (this file)
    data_loader.py          → Loads preprocessed images for training
    model.py                → U-Net VGG16 architecture
    train.py                → Training loop
"""

import os
import re
import argparse
import numpy as np
import cv2
import yaml

def merge_masks(mask_dir, extension=".png"):
    """
    Finds all multi-mask cases and merges them.

    Parameters
    ----------
    mask_dir : str
        Directory containing preprocessed mask PNGs.
    extension : str
        File extension (e.g., ".png").
    """
    mask_files = sorted([
        f for f in os.listdir(mask_dir)
        if f.endswith(extension) and "_MASK_" in f
    ])

    # Regex to extract base and mask number
    # Example: Mass-Training_P_01656_LEFT_MLO_MASK_3___PRE.png
    #   group 1: Mass-Training_P_01656_LEFT_MLO
    #   group 2: 3
    pattern = re.compile(
        r"^(.+?)_MASK_(\d+)___PRE" + re.escape(extension) + r"$"
    )

    # Group masks by base
    base_to_files = {}
    for mf in mask_files:
        m = pattern.match(mf)
        if not m:
            print(f"  WARNING: skipping {mf} (didn't match pattern)")
            continue

        base = m.group(1)
        if base not in base_to_files:
            base_to_files[base] = []
        base_to_files[base].append(mf)

    # Count cases
    single = sum(1 for v in base_to_files.values() if len(v) == 1)
    multi = sum(1 for v in base_to_files.values() if len(v) >= 2)

    print(f"Total unique mammograms with masks: {len(base_to_files)}")
    print(f"  Single mask (no merge needed): {single}")
    print(f"  Multiple masks (will merge):   {multi}")
    print()

    # Merge
    merged_count = 0
    skipped_count = 0

    for base, files in sorted(base_to_files.items()):
        if len(files) < 2:
            skipped_count += 1
            continue

        # Load all masks for this base
        masks = []
        for mf in sorted(files):
            path = os.path.join(mask_dir, mf)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  ERROR: could not read {mf}")
                continue
            masks.append(img)

        if len(masks) < 2:
            continue

        # Verify all masks have the same shape
        shapes = [m.shape for m in masks]
        if len(set(shapes)) > 1:
            print(f"  WARNING: shape mismatch for {base}: {shapes}")
            # Resize all to the first mask's shape
            target_shape = masks[0].shape
            for i in range(1, len(masks)):
                if masks[i].shape != target_shape:
                    masks[i] = cv2.resize(
                        masks[i],
                        (target_shape[1], target_shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )

        # OR all masks together
        merged = np.zeros_like(masks[0])
        for m in masks:
            merged = np.maximum(merged, m)

        # Save merged mask
        # Individual: Mass-Training_P_01656_LEFT_MLO_MASK_1___PRE.png
        # Merged:     Mass-Training_P_01656_LEFT_MLO_MASK___PRE.png
        merged_name = base + "_MASK___PRE" + extension
        merged_path = os.path.join(mask_dir, merged_name)
        cv2.imwrite(merged_path, merged)

        merged_count += 1
        print(f"  MERGED [{merged_count}]: {merged_name} ({len(masks)} masks)")

    print()
    print("=" * 50)
    print("  MERGE RESULTS")
    print("=" * 50)
    print(f"  Merged:  {merged_count}")
    print(f"  Skipped (single mask): {skipped_count}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge multi-tumour masks into one per mammogram"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    mask_dir = config["preprocessing"]["output_mask_dir"]
    extension = config["preprocessing"]["output_format"]

    print("=" * 50)
    print("  Merge Multi-Tumour Masks")
    print("=" * 50)

    merge_masks(mask_dir, extension)