# =============================================================================
#  prepare_kermany_dataset.py
#  Parses Kermany Chest X-Ray Dataset (Kaggle) & Organizes 3 Classes
#
#  Classes Organized:
#    1. NORMAL     ← from NORMAL/
#    2. BACTERIA   ← from PNEUMONIA/*bacteria*.jpeg
#    3. VIRUS      ← from PNEUMONIA/*virus*.jpeg
#
#  Usage:
#      python prepare_kermany_dataset.py
# =============================================================================

import os
import shutil
import zipfile
from pathlib import Path

# Paths configuration
BASE_DIR = Path(__file__).parent.resolve()
ZIP_PATH = BASE_DIR / "chest-xray-pneumonia.zip"
DATASET_DIR = BASE_DIR / "dataset"

def extract_zip_if_needed():
    """Extract chest-xray-pneumonia.zip if dataset folder doesn't exist."""
    if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
        print(f"[INFO] Dataset folder '{DATASET_DIR.name}' already exists.")
        return

    if ZIP_PATH.exists():
        print(f"[INFO] Extracting '{ZIP_PATH.name}' to '{DATASET_DIR}'...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATASET_DIR)
        print("[OK] Extraction complete.")
    else:
        print(f"[WARN] Zip file '{ZIP_PATH.name}' not found. Please place dataset in 'dataset/'.")

def organize_3_class_split():
    """
    Scans dataset directories (train, test, val) and splits PNEUMONIA/
    into BACTERIA/ and VIRUS/ subfolders by parsing filenames.
    """
    print("[INFO] Organizing 3-class folder structure (NORMAL, BACTERIA, VIRUS)...")
    
    # Locate dataset root (handles unzipped chest_xray nested folders)
    possible_roots = [
        DATASET_DIR,
        DATASET_DIR / "chest_xray",
        DATASET_DIR / "chest_xray" / "chest_xray",
    ]
    
    root_dir = next((p for p in possible_roots if p.exists() and (p / "train").exists()), DATASET_DIR)
    
    splits = ["train", "test", "val"]
    total_stats = {"NORMAL": 0, "BACTERIA": 0, "VIRUS": 0}

    for split in splits:
        split_path = root_dir / split
        if not split_path.exists():
            continue

        pneu_path = split_path / "PNEUMONIA"
        if not pneu_path.exists():
            continue

        bac_dir = pneu_path / "BACTERIA"
        vir_dir = pneu_path / "VIRUS"

        bac_dir.mkdir(parents=True, exist_ok=True)
        vir_dir.mkdir(parents=True, exist_ok=True)

        bac_count = 0
        vir_count = 0
        normal_count = len(list((split_path / "NORMAL").glob("*"))) if (split_path / "NORMAL").exists() else 0

        # Scan all images in PNEUMONIA directory
        for img_file in pneu_path.glob("*.*"):
            if img_file.is_dir():
                continue

            name_lower = img_file.name.lower()
            if "bacteria" in name_lower:
                dest = bac_dir / img_file.name
                shutil.move(str(img_file), str(dest))
                bac_count += 1
            elif "virus" in name_lower:
                dest = vir_dir / img_file.name
                shutil.move(str(img_file), str(dest))
                vir_count += 1

        print(f"[{split.upper()}] Normal: {normal_count} | Bacteria: {bac_count} | Virus: {vir_count}")
        total_stats["NORMAL"] += normal_count
        total_stats["BACTERIA"] += bac_count
        total_stats["VIRUS"] += vir_count

    print("=" * 60)
    print("3-Class Dataset Preparation Complete!")
    print(f"  • Normal images   : {total_stats['NORMAL']}")
    print(f"  • Bacterial images: {total_stats['BACTERIA']}")
    print(f"  • Viral images    : {total_stats['VIRUS']}")
    print("=" * 60)

if __name__ == "__main__":
    extract_zip_if_needed()
    organize_3_class_split()
