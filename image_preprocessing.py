"""
=============================================
 Image Preprocessing Pipeline
=============================================

This file takes raw .dcm mammogram files and
produces clean, preprocessed .png images ready
for model training.

Pipeline steps (for full mammograms):
    Step 1 — Crop borders
    Step 2 — Min-max normalise
    Step 3 — Remove artefacts (binarise → clean → largest blob → apply mask)
    Step 4 — Horizontal flip (breast always on left side)
    Step 5 — CLAHE enhancement
    Step 6 — Pad into square
    Step 7 — Final normalise to [0, 255]

Pipeline steps (for ROI masks):
    Step 0 — Resize to match FULL (if shapes differ)
    Step 1 — Crop borders (same as FULL)
    Step 2 — Horizontal flip (same as FULL)
    Step 3 — Pad into square

Shape mismatch note:
    78 out of 1,696 FULL-MASK pairs have different shapes.
    The FULL is ~1.149x bigger than the MASK in both
    dimensions. This is a known CBIS-DDSM dataset issue.
    The fix is to resize the MASK to match the FULL using
    nearest-neighbor interpolation (keeps the mask binary).

Usage:
    python image_preprocessing.py --config config.yaml

Project structure:
    config.yaml             → All hyperparameters
    extract_dcm.py          → Flattens nested .dcm files
    image_preprocessing.py  → Cleans raw .dcm mammograms (this file)
    data_loader.py          → Loads preprocessed images for training
    model.py                → U-Net VGG16 architecture
    train.py                → Training loop
"""

import os
import logging
import numpy as np
import cv2
import pydicom
import yaml
import argparse
from skimage.filters import threshold_li
# ============================================================
#  LOGGING
# ============================================================
logging.basicConfig(
    filename="preprocessing.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("preprocessing")


# ============================================================
#  STEP 1 — CROP BORDERS
# ============================================================
# Problem: Raw mammograms have bright white borders and
# corners that could confuse the model.
#
# Solution: Trim a fixed percentage from each edge.
# 1% from left/right, 4% from top/bottom.
# ============================================================


def crop_borders(img, l=0.01, r=0.01, u=0.04, d=0.04):
    """
    Crops a percentage of border from each side of the image.

    Parameters
    ----------
    img : numpy.ndarray
        The image to crop.
    l, r : float
        Percentage to crop from left and right.
    u, d : float
        Percentage to crop from top (up) and bottom (down).

    Returns
    -------
    cropped_img : numpy.ndarray
        The cropped image.
    """
    nrows, ncols = img.shape

    l_crop = int(ncols * l)
    r_crop = int(ncols * (1 - r))
    u_crop = int(nrows * u)
    d_crop = int(nrows * (1 - d))

    cropped_img = img[u_crop:d_crop, l_crop:r_crop]

    return cropped_img


# ============================================================
#  STEP 2 — MIN-MAX NORMALISE
# ============================================================
# Problem: Different mammograms have different pixel value
# ranges (e.g. 20-200 vs 50-240). We need them all on the
# same scale.
#
# Solution: Rescale all values to [0, 1].
# ============================================================


def min_max_normalise(img):
    """
    Min-max normalises the image to [0, 1].

    Parameters
    ----------
    img : numpy.ndarray
        The image to normalise.

    Returns
    -------
    norm_img : numpy.ndarray
        The normalised image.
    """
    img_min, img_max = img.min(), img.max()

    if img_max - img_min > 0:
        norm_img = (img - img_min) / (img_max - img_min)
    else:
        norm_img = np.zeros_like(img, dtype=np.float64)

    return norm_img


# ============================================================
#  STEP 3a — GLOBAL BINARISE
# ============================================================
# Problem: We need to separate the breast from the
# background and artefacts.
#
# Solution: Convert the image to binary — white (1) where
# pixels are above a threshold, black (0) elsewhere.
# ============================================================


def global_binarise(img, thresh, maxval):
    """
    Binarises the image based on a global threshold.

    Parameters
    ----------
    img : numpy.ndarray
        The image to binarise.
    thresh : float
        Threshold value. Pixels >= thresh become maxval.
    maxval : int
        Value assigned to pixels above threshold.

    Returns
    -------
    binarised_img : numpy.ndarray
        The binarised image of {0, maxval}.
    """
    binarised_img = np.zeros(img.shape, np.uint8)
    binarised_img[img >= thresh] = maxval

    return binarised_img



def li_binarise(img):
    thresh = threshold_li(img)
    binarised = np.zeros(img.shape, np.uint8)
    binarised[img >= thresh] = 1
    return binarised
# ============================================================
#  STEP 3b — EDIT MASK (MORPHOLOGICAL OPERATIONS)
# ============================================================
# Problem: The binary mask has noise (small white specks)
# and rough edges.
#
# Solution: Opening removes noise. Extra dilation expands
# the breast boundary to create a safety margin.
# ============================================================


def edit_mask(mask, ksize=(23, 23), operation="open"):
    """
    Cleans the binary mask using morphological operations.

    Parameters
    ----------
    mask : numpy.ndarray
        The binary mask to clean.
    ksize : tuple
        Size of the structuring element (kernel).
    operation : str
        "open" or "close".

    Returns
    -------
    edited_mask : numpy.ndarray
        The cleaned mask.
    """
    kernel = cv2.getStructuringElement(
        shape=cv2.MORPH_RECT, ksize=ksize
    )

    if operation == "open":
        edited_mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )
    elif operation == "close":
        edited_mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

    # Extra dilation for safety margin.
    edited_mask = cv2.morphologyEx(
        edited_mask, cv2.MORPH_DILATE, kernel
    )

    return edited_mask


# ============================================================
#  STEP 3c — SORT CONTOURS BY AREA
# ============================================================
# Problem: After binarisation, both the breast and artefacts
# are white. We need to identify the breast.
#
# Solution: The breast is the largest white region. Sort
# contours by area and keep the biggest one.
# ============================================================


def sort_contours_by_area(contours, reverse=True):
    """
    Sorts contours by area in descending order.

    Parameters
    ----------
    contours : list
        List of contours to sort.
    reverse : bool
        If True, sort in descending order (largest first).

    Returns
    -------
    sorted_contours : list
        Sorted contours.
    """
    sorted_contours = sorted(
        contours, key=cv2.contourArea, reverse=reverse
    )

    return sorted_contours


# ============================================================
#  STEP 3d — KEEP X LARGEST BLOBS
# ============================================================


def x_largest_blobs(mask, top_x=1, reverse=True):
    """
    Finds contours in the mask and keeps only the top X
    largest ones.

    Parameters
    ----------
    mask : numpy.ndarray
        Binary mask to find contours in.
    top_x : int
        Number of largest contours to keep.

    Returns
    -------
    n_contours : int
        Total number of contours found.
    x_largest : numpy.ndarray
        Mask containing only the top X largest contours.
    """
    contours, _ = cv2.findContours(
        image=mask,
        mode=cv2.RETR_EXTERNAL,
        method=cv2.CHAIN_APPROX_NONE,
    )

    n_contours = len(contours)

    if n_contours > 0:
        if n_contours < top_x or top_x is None:
            top_x = n_contours

        sorted_contours = sort_contours_by_area(
            contours, reverse=reverse
        )
        x_largest_contours = sorted_contours[0:top_x]

        to_draw_on = np.zeros(mask.shape, np.uint8)
        x_largest = cv2.drawContours(
            image=to_draw_on,
            contours=x_largest_contours,
            contourIdx=-1,
            color=1,
            thickness=-1,
        )
    else:
        x_largest = mask

    return n_contours, x_largest


# ============================================================
#  STEP 3e — APPLY MASK
# ============================================================
# Problem: We have the clean breast mask and the original
# normalised image. We need to combine them.
#
# Solution: Keep everything under the white mask region.
# Set everything else to black (0).
# ============================================================


def apply_mask(img, mask):
    """
    Applies a binary mask to an image. Keeps white regions,
    blacks out everything else.

    Parameters
    ----------
    img : numpy.ndarray
        The image to mask.
    mask : numpy.ndarray
        The binary mask to apply.

    Returns
    -------
    masked_img : numpy.ndarray
        The masked image.
    """
    masked_img = img.copy()
    masked_img[mask == 0] = 0

    return masked_img


# ============================================================
#  STEP 4 — CHECK AND MAKE HORIZONTAL FLIP
# ============================================================
# Problem: Some mammograms have the breast on the left,
# others on the right. We need consistency.
#
# Solution: Check which side has more white pixels.
# If the breast is on the right, flip horizontally.
# ============================================================


def check_lr_flip(mask):
    """
    Checks if the image needs to be flipped horizontally.
    The breast should be on the left side (facing right).

    Parameters
    ----------
    mask : numpy.ndarray
        The binary mask of the breast.

    Returns
    -------
    lr_flip : bool
        True if the image needs to be flipped.
    """
    nrows, ncols = mask.shape
    x_center = ncols // 2

    col_sum = mask.sum(axis=0)
    left_sum = sum(col_sum[0:x_center])
    right_sum = sum(col_sum[x_center:-1])

    lr_flip = left_sum < right_sum

    return lr_flip


def make_lr_flip(img):
    """
    Flips the image horizontally.

    Parameters
    ----------
    img : numpy.ndarray
        The image to flip.

    Returns
    -------
    flipped_img : numpy.ndarray
        The flipped image.
    """
    flipped_img = np.fliplr(img)

    return flipped_img


# ============================================================
#  STEP 5 — CLAHE ENHANCEMENT
# ============================================================
# Problem: Mammograms have poor contrast — subtle tissue
# differences are hard to see.
#
# Solution: CLAHE (Contrast Limited Adaptive Histogram
# Equalisation) enhances local contrast without
# over-amplifying noise.
# ============================================================


def clahe(img, clip=2.0, tile=(8, 8)):
    """
    Applies CLAHE to enhance image contrast.

    Parameters
    ----------
    img : numpy.ndarray
        The image to enhance.
    clip : float
        Threshold for contrast limiting.
    tile : tuple
        Grid size for local histogram equalisation.

    Returns
    -------
    clahe_img : numpy.ndarray
        The contrast-enhanced image.
    """
    # Convert to uint8 [0, 255] for CLAHE.
    img_uint8 = cv2.normalize(
        img, None, alpha=0, beta=255,
        norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F,
    ).astype("uint8")

    clahe_create = cv2.createCLAHE(
        clipLimit=clip, tileGridSize=tile
    )
    clahe_img = clahe_create.apply(img_uint8)

    return clahe_img


# ============================================================
#  STEP 6 — PAD INTO SQUARE
# ============================================================
# Problem: Mammograms are taller than they are wide.
# Most models expect square inputs.
#
# Solution: Add black pixels to the shorter side to
# make the image square.
# ============================================================


def pad(img):
    """
    Pads the image into a square with black pixels.

    Parameters
    ----------
    img : numpy.ndarray
        The image to pad.

    Returns
    -------
    padded_img : numpy.ndarray
        The padded square image.
    """
    nrows, ncols = img.shape

    if nrows != ncols:
        max_dim = max(nrows, ncols)
        padded_img = np.zeros(shape=(max_dim, max_dim))
        padded_img[:nrows, :ncols] = img
    else:
        padded_img = img

    return padded_img


# ============================================================
#  FULL MAMMOGRAM PREPROCESSING PIPELINE
# ============================================================
# Chains all steps together for a full mammogram.
# ============================================================


def preprocess_full_mammogram(img, config_pre):
    """
    Runs the complete preprocessing pipeline on a full
    mammogram image.

    Parameters
    ----------
    img : numpy.ndarray
        The raw mammogram pixel array from the .dcm file.
    config_pre : dict
        The preprocessing section of the config.

    Returns
    -------
    img_pre : numpy.ndarray
        The preprocessed mammogram.
    lr_flip : bool
        Whether the image was flipped. Needed to apply
        the same flip to the corresponding mask.
    """
    # Step 1: Crop borders.
    cropped = crop_borders(
        img,
        l=config_pre["cropBorders"]["l"],
        r=config_pre["cropBorders"]["r"],
        u=config_pre["cropBorders"]["u"],
        d=config_pre["cropBorders"]["d"],
    )

    # Step 2: Min-max normalise.
    normed = min_max_normalise(cropped)

    # Step 3: Remove artefacts.
    binarised = li_binarise(
        normed
        #thresh=config_pre["li_binarise"], #config_pre["globalBinarise"]["thresh"]
        #maxval=config_pre["li_binarise"], #config_pre["globalBinarise"]["maxval"]
    )
    edited = edit_mask(
        binarised,
        ksize=(
            config_pre["editMask"]["ksize"],
            config_pre["editMask"]["ksize"],
        ),
        operation=config_pre["editMask"]["operation"],
    )
    _, largest_mask = x_largest_blobs(
        edited,
        top_x=config_pre["xLargestBlobs"]["top_x"],
        reverse=config_pre["sortContourByArea"]["reverse"],
    )
    masked = apply_mask(normed, largest_mask)

    # Step 4: Horizontal flip.
    lr_flip = check_lr_flip(largest_mask)
    if lr_flip:
        flipped = make_lr_flip(masked)
    else:
        flipped = masked

    # Step 5: CLAHE enhancement.
    clahe_img = clahe(
        flipped,
        clip=config_pre["clahe"]["clip"],
        tile=(
            config_pre["clahe"]["tile"],
            config_pre["clahe"]["tile"],
        ),
    )
    clahe_img = cv2.medianBlur(clahe_img, 5)
    # Step 6: Pad into square.
    #padded = pad(clahe_img)

    # Step 7: Final normalise to [0, 255] for saving as .png.
    img_pre = cv2.normalize(
        clahe_img, None, alpha=0, beta=255,
        norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F,
    )

    return img_pre, lr_flip


# ============================================================
#  MASK PREPROCESSING PIPELINE
# ============================================================
# Simpler pipeline for ROI masks — resize, crop, flip, pad.
# No normalisation, no artefact removal, no CLAHE.
#
# Shape mismatch:
#   78 of 1,696 FULL-MASK pairs have different shapes.
#   The FULL is ~1.149x bigger (has extra borders).
#   We resize the MASK to match the FULL using
#   nearest-neighbor interpolation to keep it binary.
# ============================================================


def preprocess_mask(mask, lr_flip, config_pre, full_shape=None):
    """
    Runs the preprocessing pipeline on a ROI mask.

    Parameters
    ----------
    mask : numpy.ndarray
        The raw mask pixel array from the .dcm file.
    lr_flip : bool
        Whether the corresponding mammogram was flipped.
    config_pre : dict
        The preprocessing section of the config.
    full_shape : tuple or None
        (rows, cols) of the corresponding FULL mammogram.
        If provided and different from mask shape, the mask
        is resized to match before cropping.

    Returns
    -------
    mask_pre : numpy.ndarray
        The preprocessed mask.
    """
    # Step 0: Resize to match FULL if shapes differ.
    if full_shape is not None and mask.shape != full_shape:
        mask = cv2.resize(
            mask,
            (full_shape[1], full_shape[0]),  # (width, height)
            interpolation=cv2.INTER_NEAREST,
        )
        logger.info(
            f"Resized mask from {mask.shape} to {full_shape}"
        )

    # Step 1: Crop borders (same crop as the mammogram).
    cropped = crop_borders(
        mask,
        l=config_pre["cropBorders"]["l"],
        r=config_pre["cropBorders"]["r"],
        u=config_pre["cropBorders"]["u"],
        d=config_pre["cropBorders"]["d"],
    )

    # Step 2: Horizontal flip (same flip as the mammogram).
    if lr_flip:
        cropped = make_lr_flip(cropped)

    # Step 3: Pad into square.
    #mask_pre = pad(cropped)

    return cropped


# ============================================================
#  MAIN — PROCESS ALL IMAGES
# ============================================================


def main(config):
    """
    Main function. Iterates through all FULL mammograms,
    preprocesses each one, finds matching MASK(s), and
    preprocesses those with the same crop/flip settings.

    Matching logic:
        FULL: Mass-Training_P_00001_LEFT_CC_FULL.dcm
        MASK: Mass-Training_P_00001_LEFT_CC_MASK_1.dcm
        Base: Mass-Training_P_00001_LEFT_CC

        We match by stripping _FULL.dcm from the FULL filename
        and finding all MASKs that start with that base + _MASK_.

    Parameters
    ----------
    config : dict
        The full configuration dictionary.
    """
    config_pre = config["preprocessing"]

    input_path = config_pre["input_dir"]
    output_full_path = config_pre["output_full_dir"]
    output_mask_path = config_pre["output_mask_dir"]
    output_format = config_pre["output_format"]

    # Create output directories.
    os.makedirs(output_full_path, exist_ok=True)
    os.makedirs(output_mask_path, exist_ok=True)

    # =============================================
    #  Collect and sort files.
    # =============================================
    all_files = sorted(os.listdir(input_path))
    full_files = [f for f in all_files if "_FULL" in f and f.endswith(".dcm")]
    mask_files = [f for f in all_files if "_MASK_" in f and f.endswith(".dcm")]

    print(f"Found {len(full_files)} full mammograms")
    print(f"Found {len(mask_files)} masks")
    logger.info(
        f"Found {len(full_files)} full, {len(mask_files)} masks"
    )

    # =============================================
    #  Process each FULL and its matching MASKs.
    # =============================================
    full_count = 0
    mask_count = 0
    mismatch_count = 0
    error_count = 0

    for full_file in full_files:

        full_path = os.path.join(input_path, full_file)

        # --------------------------------------------------
        #  Read FULL mammogram.
        # --------------------------------------------------
        try:
            ds = pydicom.dcmread(full_path)
            fullmamm = ds.pixel_array
        except Exception as ex:
            logger.error(f"Cannot read {full_path}: {ex}")
            error_count += 1
            continue

        full_shape = fullmamm.shape

        # --------------------------------------------------
        #  Preprocess FULL mammogram.
        # --------------------------------------------------
        fullmamm_pre, lr_flip = preprocess_full_mammogram(
            fullmamm, config_pre
        )

        # Save preprocessed FULL.
        save_name = full_file.replace(".dcm", "___PRE" + output_format)
        save_path = os.path.join(output_full_path, save_name)
        cv2.imwrite(save_path, fullmamm_pre)

        full_count += 1
        logger.info(f"DONE FULL [{full_count}]: {full_file}")

        if full_count % 100 == 0:
            print(f"  Processed {full_count}/{len(full_files)} FULLs...")

        # --------------------------------------------------
        #  Find matching MASKs.
        #  FULL: Mass-Training_P_00001_LEFT_CC_FULL.dcm
        #  Base: Mass-Training_P_00001_LEFT_CC
        #  MASK: Mass-Training_P_00001_LEFT_CC_MASK_1.dcm
        # --------------------------------------------------
        base = full_file.replace("_FULL.dcm", "")
        matching = [
            f for f in mask_files
            if f.startswith(base + "_MASK_")
        ]

        # --------------------------------------------------
        #  Preprocess each matching MASK.
        # --------------------------------------------------
        for mask_file in matching:

            mask_path = os.path.join(input_path, mask_file)

            try:
                mask_ds = pydicom.dcmread(mask_path)
                mask = mask_ds.pixel_array
            except Exception as ex:
                logger.error(f"Cannot read {mask_path}: {ex}")
                error_count += 1
                continue

            # Check shape mismatch.
            if mask.shape != full_shape:
                mismatch_count += 1
                logger.warning(
                    f"Shape mismatch: {full_file} {full_shape} "
                    f"vs {mask_file} {mask.shape} — resizing mask"
                )

            # Preprocess mask (resize if needed).
            mask_pre = preprocess_mask(
                mask, lr_flip, config_pre,
                full_shape=full_shape,
            )

            # Save preprocessed MASK.
            save_name = mask_file.replace(
                ".dcm", "___PRE" + output_format
            )
            save_path = os.path.join(output_mask_path, save_name)
            cv2.imwrite(save_path, mask_pre)

            mask_count += 1
            logger.info(f"DONE MASK: {mask_file}")

    # =============================================
    #  Summary.
    # =============================================
    print()
    print("=" * 50)
    print("  PREPROCESSING RESULTS")
    print("=" * 50)
    print(f"  FULLs processed:     {full_count}")
    print(f"  MASKs processed:     {mask_count}")
    print(f"  Shape mismatches:    {mismatch_count} (resized)")
    print(f"  Errors:              {error_count}")
    print("=" * 50)

    logger.info(
        f"Done: {full_count} fulls, {mask_count} masks, "
        f"{mismatch_count} resized, {error_count} errors"
    )


# ============================================================
#  ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Preprocess raw mammogram .dcm files"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print("=" * 50)
    print("  Mammogram Preprocessing Pipeline")
    print("=" * 50)

    main(config)

    print()
    print("  Preprocessing complete.")
