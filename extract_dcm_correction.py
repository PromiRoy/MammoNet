"""
=============================================
 Extract and Flatten CBIS-DDSM .dcm Files
=============================================

Problem:
    The .dcm files downloaded from CBIS-DDSM are stored
    in a deeply nested folder structure like this:

    CBIS-DDSM/
    ├── 1.3.6.1.4.1.9590.100.../
    │   └── 1-1.dcm        ← buried in numeric folders!

    Every file is named "1-1.dcm" or "1-2.dcm" — you can't
    tell what's what from the filename.

Solution:
    This script extracts ONLY Mass files (Mass-Training and
    Mass-Test) that have valid SeriesDescription metadata.

    It classifies each file using SeriesDescription:
        "full mammogram images"  →  FULL
        "cropped images"         →  CROP
        "ROI mask images"        →  MASK

    Files without SeriesDescription are skipped (these are
    566 files with broken metadata baked into the CBIS-DDSM
    dataset — all belong to Calc patients, not Mass).

    After running this, your folder looks like:
    destination/
    ├── Mass-Training_P_00001_LEFT_CC_FULL.dcm
    ├── Mass-Training_P_00001_LEFT_CC_CROP_1.dcm
    ├── Mass-Training_P_00001_LEFT_CC_MASK_1.dcm
    └── ...

Naming convention:
    Full mammograms:  {prefix}_P_{id}_{side}_{view}_FULL.dcm
    Cropped images:   {prefix}_P_{id}_{side}_{view}_CROP_{n}.dcm
    Mask images:      {prefix}_P_{id}_{side}_{view}_MASK_{n}.dcm

    Where:
        prefix = Mass-Training or Mass-Test
        id     = patient number (e.g., 00001)
        side   = LEFT or RIGHT
        view   = CC or MLO
        n      = abnormality number (1, 2, 3, ...)

Expected output:
    FULL: 1,592 (some mammograms have multiple masses)
    MASK: 1,696 (one per abnormality)
    CROP: 1,696 (one per abnormality)
    MASK == CROP always

Usage:
    python extract_dcm.py \\
        --source ~/mammogram_project/data/raw/CBIS-DDSM \\
        --dest ~/mammogram_project/data/flattened

Project structure:
    extract_dcm_correction.py          → Flattens nested .dcm files (this file)
    image_preprocessing.py  → Cleans raw .dcm mammograms
    data_loader.py          → Loads preprocessed images for training
    model.py                → U-Net VGG16 architecture
    train.py                → Training loop
    config.yaml             → All hyperparameters
"""

import os
import shutil
import logging
import argparse
import pydicom

# ============================================================
#  LOGGING
# ============================================================
logging.basicConfig(
    filename="extract_dcm.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("extract_dcm")


# ============================================================
#  CLASSIFY .DCM FILE USING SeriesDescription
# ============================================================
# Only uses SeriesDescription — no fallbacks, no guessing.
# If SeriesDescription is missing, the file is skipped.
# If PatientID doesn't start with Mass-, the file is skipped.
# ============================================================


def classify_dcm(dcm_path):
    """
    Reads a .dcm file's metadata and determines its type
    and generates a descriptive filename.

    Only processes Mass files with valid SeriesDescription.
    Everything else is skipped.

    Parameters
    ----------
    dcm_path : str
        Path to the .dcm file.

    Returns
    -------
    new_name : str or None
        Descriptive filename, or None if file should be skipped.
    file_type : str or None
        "FULL", "CROP", "MASK", or None.
    """
    # ----------------------------------------------------------
    #  Step 1: Read DICOM metadata (headers only, no pixels).
    # ----------------------------------------------------------
    try:
        ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    except Exception as ex:
        logger.error(f"Cannot read {dcm_path}: {ex}")
        return None, None

    # ----------------------------------------------------------
    #  Step 2: Get PatientID. Skip if missing.
    # ----------------------------------------------------------
    patient_id = getattr(ds, "PatientID", None)
    if patient_id is None:
        logger.warning(f"No PatientID: {dcm_path}")
        return None, None

    # ----------------------------------------------------------
    #  Step 3: Skip if not a Mass file.
    # ----------------------------------------------------------
    if not (patient_id.startswith("Mass-Training_") or
            patient_id.startswith("Mass-Test_")):
        return None, None

    # ----------------------------------------------------------
    #  Step 4: Get SeriesDescription. Skip if missing.
    # ----------------------------------------------------------
    series_desc = getattr(ds, "SeriesDescription", None)
    if series_desc is None:
        logger.warning(
            f"No SeriesDescription for {patient_id}: {dcm_path}"
        )
        return None, None

    series_desc = str(series_desc).lower()

    # ----------------------------------------------------------
    #  Step 5: Classify based on SeriesDescription.
    # ----------------------------------------------------------

    # === FULL MAMMOGRAM ===
    if "full" in series_desc:
        new_name = patient_id + "_FULL.dcm"
        return new_name, "FULL"

    # === CROPPED IMAGE ===
    elif "crop" in series_desc:
        # PatientID for crops has a suffix number:
        # Mass-Training_P_00001_LEFT_CC_1
        # The _1 is the abnormality number.
        suffix = patient_id.split("_")[-1]
        if suffix.isdigit():
            base = patient_id.rsplit("_" + suffix, 1)[0]
            new_name = base + "_CROP_" + suffix + ".dcm"
            return new_name, "CROP"
        else:
            logger.warning(
                f"CROP but no digit suffix: {patient_id}"
            )
            return None, None

    # === ROI MASK ===
    elif "mask" in series_desc:
        suffix = patient_id.split("_")[-1]
        if suffix.isdigit():
            base = patient_id.rsplit("_" + suffix, 1)[0]
            new_name = base + "_MASK_" + suffix + ".dcm"
            return new_name, "MASK"
        else:
            logger.warning(
                f"MASK but no digit suffix: {patient_id}"
            )
            return None, None

    # === UNKNOWN ===
    else:
        logger.warning(
            f"Unknown SeriesDescription '{series_desc}' "
            f"for {patient_id}"
        )
        return None, None


# ============================================================
#  COPY FILE TO DESTINATION
# ============================================================
# Uses copy (not move) to keep raw data intact.
# Skips duplicates silently.
# ============================================================


def copy_dcm(dest_dir, source_path, dcm_filename):
    """
    Copies a .dcm file to the destination directory.
    Skips if a file with the same name already exists.

    Parameters
    ----------
    dest_dir : str
        Destination folder.
    source_path : str
        Full path of the file to copy.
    dcm_filename : str
        Filename only (no path).

    Returns
    -------
    copied : bool
        True if file was copied, False if skipped (duplicate).
    """
    dest_path = os.path.join(dest_dir, dcm_filename)

    if not os.path.exists(dest_path):
        shutil.copy2(source_path, dest_path)
        return True
    else:
        logger.warning(f"Duplicate skipped: {dcm_filename}")
        return False


# ============================================================
#  COUNT .DCM FILES
# ============================================================


def count_dcm_files(directory):
    """
    Counts all .dcm files in a directory (recursively).

    Parameters
    ----------
    directory : str
        The directory to search.

    Returns
    -------
    count : int
        Number of .dcm files found.
    """
    count = 0
    for rootdir, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith(".dcm"):
                count += 1
    return count


# ============================================================
#  MAIN FUNCTION
# ============================================================


def main(source_dir, dest_dir):
    """
    Main function. Scans the nested CBIS-DDSM folder,
    extracts only Mass files with valid SeriesDescription,
    and copies them to a flat destination directory with
    descriptive filenames.

    Parameters
    ----------
    source_dir : str
        Path to the nested CBIS-DDSM folder.
    dest_dir : str
        Path where flattened .dcm files should go.
    """

    os.makedirs(dest_dir, exist_ok=True)

    # =============================================
    #  Step 1: Count total files.
    # =============================================
    total = count_dcm_files(source_dir)
    print(f"Total .dcm files in source: {total}")

    # =============================================
    #  Step 2: Classify and copy Mass files.
    # =============================================
    print()
    print("Extracting Mass files with SeriesDescription...")
    print("=" * 50)

    copied_count = 0
    skipped_count = 0
    duplicate_count = 0
    stats = {"FULL": 0, "CROP": 0, "MASK": 0}

    processed = 0
    for (curdir, dirs, files) in os.walk(source_dir):
        for f in files:
            if f.endswith(".dcm"):
                processed += 1
                old_path = os.path.join(curdir, f)

                # Classify.
                new_name, file_type = classify_dcm(old_path)

                if new_name and file_type:
                    # Copy to destination.
                    was_copied = copy_dcm(
                        dest_dir, old_path, new_name
                    )
                    if was_copied:
                        copied_count += 1
                        stats[file_type] += 1
                    else:
                        duplicate_count += 1
                else:
                    skipped_count += 1

                # Progress update every 2000 files.
                if processed % 2000 == 0:
                    print(f"  Processed {processed}/{total}...")

    # =============================================
    #  Step 3: Summary.
    # =============================================
    print()
    print("=" * 50)
    print("  EXTRACTION RESULTS")
    print("=" * 50)
    print(f"  Total scanned:         {processed}")
    print(f"  Copied (Mass only):    {copied_count}")
    print(f"    FULL: {stats['FULL']}")
    print(f"    MASK: {stats['MASK']}")
    print(f"    CROP: {stats['CROP']}")
    print(f"  Skipped (Calc/bad):    {skipped_count}")
    print(f"  Duplicates:            {duplicate_count}")
    print("=" * 50)
    print()

    if stats["MASK"] == stats["CROP"]:
        print("  MASK == CROP. Perfect match!")
    else:
        print(
            f"  WARNING: MASK ({stats['MASK']}) != "
            f"CROP ({stats['CROP']})"
        )

    logger.info(
        f"Extraction done: FULL={stats['FULL']}, "
        f"MASK={stats['MASK']}, CROP={stats['CROP']}, "
        f"skipped={skipped_count}, dupes={duplicate_count}"
    )


# ============================================================
#  ENTRY POINT
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Extract and flatten CBIS-DDSM Mass .dcm files"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to the nested CBIS-DDSM folder",
    )
    parser.add_argument(
        "--dest",
        type=str,
        required=True,
        help="Path where flattened .dcm files should go",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("  CBIS-DDSM Extraction Tool (Mass Only)")
    print("=" * 50)
    print(f"  Source: {args.source}")
    print(f"  Destination: {args.dest}")
    print("=" * 50)
    print()

    main(source_dir=args.source, dest_dir=args.dest)

    print()
    print("  Done.")
