"""
=============================================
 Explore CBIS-DDSM Dataset
=============================================

This script explores the CBIS-DDSM dataset by:
    1. Loading and visualizing sample .dcm files
       (full mammograms, cropped images, ROI masks)
    2. Overlaying masks on mammograms
    3. Analyzing dataset statistics:
       - Abnormality type distribution (mass vs calc)
       - Mammograms with multiple abnormalities
       - Pathology distribution (benign vs malignant)
       - Breast density distribution
       - Mass shape distribution
       - Calcification type distribution

All plots are saved to an output directory.

Usage:
    python explore_dcm.py --data_dir ~/mammogram_project/data/flattened \
                          --csv_dir ~/mammogram_project/data/csv \
                          --output_dir ~/mammogram_project/exploration

Project structure:
    extract_dcm.py          → Flattens nested .dcm files
    explore_dcm.py          → Explores and visualizes data (this file)
    image_preprocessing.py  → Cleans raw .dcm mammograms
    data_loader.py          → Loads preprocessed images for training
    model.py                → U-Net VGG16 architecture
    train.py                → Training loop
    config.yaml             → All hyperparameters
"""

import os
import argparse
import numpy as np
import pandas as pd
import pydicom
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import MultipleLocator


# ============================================================
#  HELPER FUNCTIONS
# ============================================================


def load_dcm_array(dcm_path):
    """
    Reads a .dcm file and returns the pixel array.

    Parameters
    ----------
    dcm_path : str
        Path to the .dcm file.

    Returns
    -------
    pixel_array : numpy.ndarray or None
        The image data, or None if the file can't be read.
    """
    try:
        ds = pydicom.dcmread(dcm_path)
        return ds.pixel_array
    except Exception as e:
        print(f"  ERROR loading {dcm_path}: {e}")
        return None


def find_dcm(data_dir, patient_pattern, img_type):
    """
    Finds a .dcm file matching a patient pattern and image type.

    Parameters
    ----------
    data_dir : str
        Directory containing flattened .dcm files.
    patient_pattern : str
        Patient identifier (e.g. "P_00001_LEFT_CC").
    img_type : str
        Image type: "FULL", "MASK_1", "CROP_1", etc.

    Returns
    -------
    path : str or None
        Full path to the matching file, or None if not found.
    """
    for f in os.listdir(data_dir):
        if patient_pattern in f and img_type in f and f.endswith(".dcm"):
            return os.path.join(data_dir, f)
    return None


def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    """
    Truncates a colormap to a subset of its range.
    Used for creating overlay colormaps.
    """
    new_cmap = colors.LinearSegmentedColormap.from_list(
        "trunc({n},{a:.2f},{b:.2f})".format(n=cmap.name, a=minval, b=maxval),
        cmap(np.linspace(minval, maxval, n)),
    )
    return new_cmap


def save_plot(fig, output_dir, filename):
    """Saves a figure and prints confirmation."""
    path = os.path.join(output_dir, filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filename}")


# ============================================================
#  1. VISUALIZE SAMPLE MAMMOGRAMS WITH MASKS
# ============================================================


def visualize_samples(data_dir, output_dir):
    """
    Loads a few sample mammograms and their masks,
    displays them side by side, and overlays masks
    on the mammograms.
    """
    print("\n1. Visualizing sample mammograms...")
    print("-" * 40)

    # Define samples to visualize.
    # Each tuple: (patient_pattern, description)
    samples = [
        ("P_00001_LEFT_CC", "Patient 00001 LEFT CC"),
        ("P_00051_LEFT_MLO", "Patient 00051 LEFT MLO"),
    ]

    for patient_pattern, description in samples:

        # Find files.
        full_path = find_dcm(data_dir, patient_pattern, "FULL")
        mask_path = find_dcm(data_dir, patient_pattern, "MASK_1")
        crop_path = find_dcm(data_dir, patient_pattern, "CROP_1")

        if not full_path:
            print(f"  Skipping {description} — files not found.")
            continue

        # Load arrays.
        full_arr = load_dcm_array(full_path)
        mask_arr = load_dcm_array(mask_path) if mask_path else None
        crop_arr = load_dcm_array(crop_path) if crop_path else None

        # --- Plot 1: Full, Mask, Crop side by side ---
        n_cols = 1 + (1 if mask_arr is not None else 0) + (1 if crop_arr is not None else 0)
        fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]

        col = 0
        axes[col].imshow(full_arr, cmap="gray")
        axes[col].set_title("Full Mammogram")
        col += 1

        if mask_arr is not None:
            axes[col].imshow(mask_arr, cmap="gray")
            axes[col].set_title("ROI Mask")
            col += 1

        if crop_arr is not None:
            axes[col].imshow(crop_arr, cmap="gray")
            axes[col].set_title("Cropped Image")

        for ax in axes:
            ax.axis("off")

        plt.suptitle(description, fontsize=14)
        plt.tight_layout()
        save_plot(fig, output_dir, f"sample_{patient_pattern}.png")

        # --- Plot 2: Mask overlay on mammogram ---
        if mask_arr is not None and full_arr.shape == mask_arr.shape:
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            mask_alpha = np.ma.masked_where(mask_arr == 0, mask_arr)

            ax.imshow(full_arr, cmap="gray")
            ax.imshow(mask_alpha, cmap="cool", alpha=0.4)
            ax.set_title(f"{description} — Mask Overlay")
            ax.axis("off")

            plt.tight_layout()
            save_plot(fig, output_dir, f"overlay_{patient_pattern}.png")


# ============================================================
#  2. VISUALIZE MULTIPLE ABNORMALITIES
# ============================================================


def visualize_multiple_abnormalities(data_dir, output_dir):
    """
    Shows an example of a mammogram with multiple
    mass abnormalities (multiple masks and crops).
    """
    print("\n2. Visualizing multiple abnormalities...")
    print("-" * 40)

    patient_pattern = "P_00207_LEFT_MLO"
    full_path = find_dcm(data_dir, patient_pattern, "FULL")

    if not full_path:
        print(f"  Skipping — {patient_pattern} not found.")
        return

    full_arr = load_dcm_array(full_path)

    # Find all masks and crops for this patient.
    masks = []
    crops = []
    for i in range(1, 10):
        mask_path = find_dcm(data_dir, patient_pattern, f"MASK_{i}")
        crop_path = find_dcm(data_dir, patient_pattern, f"CROP_{i}")
        if mask_path:
            masks.append(load_dcm_array(mask_path))
        if crop_path:
            crops.append(load_dcm_array(crop_path))

    if len(masks) <= 1:
        print(f"  Skipping — only {len(masks)} abnormality found.")
        return

    n_abnormalities = max(len(masks), len(crops))

    fig, axes = plt.subplots(3, n_abnormalities, figsize=(5 * n_abnormalities, 15))

    # Top row: full mammogram in the center.
    for i in range(n_abnormalities):
        axes[0][i].axis("off")
    center = n_abnormalities // 2
    axes[0][center].imshow(full_arr, cmap="gray")
    axes[0][center].set_title("Full Mammogram")

    # Middle row: masks.
    for i, mask in enumerate(masks):
        axes[1][i].imshow(mask, cmap="gray")
        axes[1][i].set_title(f"ROI Mask {i + 1}")

    # Bottom row: crops.
    for i, crop in enumerate(crops):
        axes[2][i].imshow(crop, cmap="gray")
        axes[2][i].set_title(f"Cropped Image {i + 1}")

    plt.suptitle(f"{patient_pattern} — Multiple Abnormalities", fontsize=14)
    plt.tight_layout()
    save_plot(fig, output_dir, f"multiple_abnormalities_{patient_pattern}.png")


# ============================================================
#  3. DATASET STATISTICS
# ============================================================


def analyze_dataset(csv_dir, output_dir):
    """
    Loads the CSV descriptions and generates statistical
    plots about the dataset.
    """
    print("\n3. Analyzing dataset statistics...")
    print("-" * 40)

    # Load CSV files.
    mass_train_path = os.path.join(csv_dir, "Mass-Training-Description.csv")
    mass_test_path = os.path.join(csv_dir, "Mass-Test-Description.csv")
    calc_train_path = os.path.join(csv_dir, "Calc-Training-Description.csv")
    calc_test_path = os.path.join(csv_dir, "Calc-Test-Description.csv")

    dfs = {}
    for name, path in [
        ("mass_train", mass_train_path),
        ("mass_test", mass_test_path),
        ("calc_train", calc_train_path),
        ("calc_test", calc_test_path),
    ]:
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path)
            dfs[name].columns = dfs[name].columns.str.replace(" ", "_")
            print(f"  Loaded {name}: {len(dfs[name])} rows")
        else:
            print(f"  WARNING: {path} not found — skipping.")

    if len(dfs) == 0:
        print("  No CSV files found. Skipping dataset analysis.")
        return

    # Combine dataframes.
    mass_dfs = [dfs[k] for k in ["mass_train", "mass_test"] if k in dfs]
    calc_dfs = [dfs[k] for k in ["calc_train", "calc_test"] if k in dfs]

    if mass_dfs:
        mass_all = pd.concat(mass_dfs, ignore_index=True)
        mass_all["abnormality_type"] = "mass"
    else:
        mass_all = pd.DataFrame()

    if calc_dfs:
        calc_all = pd.concat(calc_dfs, ignore_index=True)
        calc_all["abnormality_type"] = "calcification"
    else:
        calc_all = pd.DataFrame()

    all_df = pd.concat([mass_all, calc_all], ignore_index=True)

    if len(all_df) == 0:
        print("  No data to analyze.")
        return

    print(f"  Total records: {len(all_df)}")

    # --- Plot 1: Abnormality type distribution ---
    if "abnormality_type" in all_df.columns:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        all_df["abnormality_type"].value_counts().plot.bar(
            ax=ax, color="#d3d3d3", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Abnormality Types")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        save_plot(fig, output_dir, "abnormality_type_distribution.png")

    # --- Plot 2: Pathology distribution ---
    if "pathology" in all_df.columns:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        all_df["pathology"].value_counts().plot.bar(
            ax=ax, color="#d3d3d3", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Pathology")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        save_plot(fig, output_dir, "pathology_distribution.png")

    # --- Plot 3: Breast density distribution ---
    if "breast_density" in all_df.columns:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        all_df["breast_density"].value_counts().sort_index().plot.bar(
            ax=ax, color="#d3d3d3", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Breast Density")
        ax.set_xlabel("Density Level")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        save_plot(fig, output_dir, "breast_density_distribution.png")

    # --- Plot 4: Pathology by breast density ---
    if "breast_density" in all_df.columns and "pathology" in all_df.columns:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        plot_df = all_df.groupby("breast_density")["pathology"].value_counts().unstack()
        plot_df.plot.bar(ax=ax, edgecolor="black")
        ax.set_ylabel("Count")
        ax.set_title("Pathology by Breast Density")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(title="Pathology")
        plt.tight_layout()
        save_plot(fig, output_dir, "pathology_by_density.png")

    # --- Plot 5: Mass shape distribution ---
    if "mass_shape" in mass_all.columns and len(mass_all) > 0:
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        mass_all["mass_shape"].value_counts().plot.bar(
            ax=ax, color="#9696fd", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Mass Shapes")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        save_plot(fig, output_dir, "mass_shape_distribution.png")

    # --- Plot 6: Mass shape by pathology ---
    if "mass_shape" in mass_all.columns and "pathology" in mass_all.columns:
        fig, ax = plt.subplots(1, 1, figsize=(14, 7))
        plot_df = mass_all.groupby("mass_shape")["pathology"].value_counts().unstack()
        plot_df.plot.bar(ax=ax, edgecolor="black")
        ax.set_ylabel("Count")
        ax.set_title("Mass Shapes by Pathology")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.legend(title="Pathology")
        plt.tight_layout()
        save_plot(fig, output_dir, "mass_shape_by_pathology.png")

    # --- Plot 7: Calcification type distribution ---
    if "calc_type" in calc_all.columns and len(calc_all) > 0:
        fig, ax = plt.subplots(1, 1, figsize=(15, 7))
        calc_all["calc_type"].value_counts().plot.bar(
            ax=ax, color="#9696fd", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Calcification Types")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center")
        plt.tight_layout()
        save_plot(fig, output_dir, "calc_type_distribution.png")

    # --- Plot 8: Calcification distribution ---
    if "calc_distribution" in calc_all.columns and len(calc_all) > 0:
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        calc_all["calc_distribution"].value_counts().plot.bar(
            ax=ax, color="#9696fd", edgecolor="black"
        )
        ax.set_ylabel("Count")
        ax.set_title("Distribution of Calcification Distribution")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        save_plot(fig, output_dir, "calc_distribution_distribution.png")

    # --- Print summary statistics ---
    print(f"\n  Summary:")
    print(f"  {'='*40}")
    if "abnormality_type" in all_df.columns:
        print(f"  Mass records: {len(mass_all)}")
        print(f"  Calc records: {len(calc_all)}")
    if "pathology" in all_df.columns:
        for pathology, count in all_df["pathology"].value_counts().items():
            print(f"  {pathology}: {count}")
    if "breast_density" in all_df.columns:
        print(f"  Density levels: {sorted(all_df['breast_density'].dropna().unique())}")


# ============================================================
#  MAIN
# ============================================================


def main(data_dir, csv_dir, output_dir):
    """
    Runs all exploration and visualization steps.

    Parameters
    ----------
    data_dir : str
        Directory with flattened .dcm files.
    csv_dir : str
        Directory with CSV description files.
    output_dir : str
        Directory to save all plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 50)
    print("  CBIS-DDSM Dataset Exploration")
    print("=" * 50)

    # Count total .dcm files.
    dcm_count = sum(1 for f in os.listdir(data_dir) if f.endswith(".dcm"))
    print(f"\n  Total .dcm files found: {dcm_count}")

    # Count by type.
    full_count = sum(1 for f in os.listdir(data_dir) if "FULL" in f and f.endswith(".dcm"))
    mask_count = sum(1 for f in os.listdir(data_dir) if "MASK" in f and f.endswith(".dcm"))
    crop_count = sum(1 for f in os.listdir(data_dir) if "CROP" in f and f.endswith(".dcm"))
    print(f"  Full mammograms: {full_count}")
    print(f"  ROI masks: {mask_count}")
    print(f"  Cropped images: {crop_count}")

    # Run explorations.
    visualize_samples(data_dir, output_dir)
    visualize_multiple_abnormalities(data_dir, output_dir)
    analyze_dataset(csv_dir, output_dir)

    print()
    print("=" * 50)
    print(f"  All plots saved to: {output_dir}")
    print("=" * 50)


# ============================================================
#  ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Explore and visualize CBIS-DDSM dataset"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing flattened .dcm files",
    )
    parser.add_argument(
        "--csv_dir",
        type=str,
        required=True,
        help="Directory containing CSV description files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./exploration_output",
        help="Directory to save plots (default: ./exploration_output)",
    )
    args = parser.parse_args()

    main(
        data_dir=args.data_dir,
        csv_dir=args.csv_dir,
        output_dir=args.output_dir,
    )
