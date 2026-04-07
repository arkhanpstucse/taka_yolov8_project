"""
01_collect_and_prepare.py
=========================
Dataset collection, organization, and split preparation for
Bangladeshi Taka Note Detection (YOLOv8).

This script:
  1. Creates the required folder structure
  2. Downloads sample images from Roboflow (if API key provided)
     OR organizes manually collected images
  3. Splits the dataset into train / valid / test
  4. Generates dataset statistics report

Usage:
    python scripts/01_collect_and_prepare.py
    python scripts/01_collect_and_prepare.py --roboflow-key YOUR_API_KEY
"""

import os
import sys
import json
import shutil
import random
import argparse
from pathlib import Path

# Add scripts dir to path for utils import
sys.path.append(str(Path(__file__).parent))
from utils import (
    ensure_dirs, count_files, get_image_paths,
    split_dataset, CLASS_NAMES, DENOMINATIONS
)

# ─── Configuration ──────────────────────────────────────────────────────────

BASE_DIR       = Path(__file__).resolve().parent.parent
DATASET_DIR    = BASE_DIR / "dataset"
RAW_DIR        = BASE_DIR / "dataset_raw"  # Put your raw images here
STATS_FILE     = BASE_DIR / "dataset_stats.json"

TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.20
TEST_RATIO     = 0.10
RANDOM_SEED    = 42

# Expected images per class
TARGET_PER_CLASS = 50


# ─── Step 1: Create Folder Structure ────────────────────────────────────────

def create_structure():
    """Create all required project directories."""
    print("\n📁 Creating folder structure...")
    dirs = [
        DATASET_DIR / "train" / "images",
        DATASET_DIR / "train" / "labels",
        DATASET_DIR / "valid" / "images",
        DATASET_DIR / "valid" / "labels",
        DATASET_DIR / "test"  / "images",
        DATASET_DIR / "test"  / "labels",
    ]
    # Also create raw collection dirs per class
    for cls in CLASS_NAMES:
        dirs.append(RAW_DIR / cls / "images")
        dirs.append(RAW_DIR / cls / "labels")

    for d in dirs:
        ensure_dirs(d)

    print("  ✅ Folder structure created.")
    print(f"  📂 Raw images go in: {RAW_DIR}/<class_name>/images/")


# ─── Step 2: Roboflow Download (Optional) ───────────────────────────────────

def download_from_roboflow(api_key, workspace, project, version=1):
    """
    Download dataset from Roboflow using the API.

    Install: pip install roboflow
    """
    try:
        from roboflow import Roboflow
    except ImportError:
        print("  ⚠️  Roboflow not installed. Run: pip install roboflow")
        return False

    print(f"\n📥 Downloading from Roboflow: {workspace}/{project} v{version}...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project)
    dataset = project.version(version).download("yolov8", location=str(DATASET_DIR))
    print(f"  ✅ Downloaded to {DATASET_DIR}")
    return True


# ─── Step 3: Organize Manually Collected Images ──────────────────────────────

def organize_manual_images():
    """
    Move images from RAW_DIR/<class>/images/ into the flat collection,
    then perform the train/valid/test split.
    """
    print("\n📦 Organizing manually collected images...")

    flat_images = RAW_DIR / "_all" / "images"
    flat_labels = RAW_DIR / "_all" / "labels"
    ensure_dirs(flat_images, flat_labels)

    total = 0
    class_counts = {}

    for cls_name in CLASS_NAMES:
        cls_img_dir = RAW_DIR / cls_name / "images"
        cls_lbl_dir = RAW_DIR / cls_name / "labels"

        if not cls_img_dir.exists():
            print(f"  ⚠️  Missing: {cls_img_dir}")
            class_counts[cls_name] = 0
            continue

        images = get_image_paths(cls_img_dir)
        class_counts[cls_name] = len(images)
        total += len(images)

        for img in images:
            # Add class prefix to avoid filename conflicts
            new_name = f"{cls_name}_{img.name}"
            shutil.copy2(img, flat_images / new_name)

            # Copy matching label
            lbl = cls_lbl_dir / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, flat_labels / f"{cls_name}_{lbl.name}")

        print(f"  [{cls_name:12s}] {len(images):3d} images")

    print(f"\n  Total collected: {total} images")

    # Warn about missing classes
    for cls_name, count in class_counts.items():
        if count < TARGET_PER_CLASS:
            print(f"  ⚠️  {cls_name}: only {count}/{TARGET_PER_CLASS} images")

    return flat_images.parent, class_counts


# ─── Step 4: Split Dataset ───────────────────────────────────────────────────

def perform_split(source_dir):
    """Split the flat dataset into train/valid/test."""
    print(f"\n✂️  Splitting dataset ({TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO})...")
    splits = split_dataset(
        source_dir=source_dir,
        output_dir=DATASET_DIR,
        train=TRAIN_RATIO,
        val=VAL_RATIO,
        test=TEST_RATIO,
        seed=RANDOM_SEED
    )
    return splits


# ─── Step 5: Statistics Report ───────────────────────────────────────────────

def generate_stats():
    """Count images in each split and save statistics."""
    print("\n📊 Generating dataset statistics...")

    stats = {}
    for split in ("train", "valid", "test"):
        img_dir = DATASET_DIR / split / "images"
        lbl_dir = DATASET_DIR / split / "labels"
        if img_dir.exists():
            stats[split] = {
                "images": count_files(img_dir, ".jpg") + count_files(img_dir, ".png"),
                "labels": count_files(lbl_dir, ".txt")
            }
        else:
            stats[split] = {"images": 0, "labels": 0}

    total_images = sum(s["images"] for s in stats.values())
    stats["total"] = total_images

    # Print summary table
    print(f"\n  {'Split':<10} {'Images':>8} {'Labels':>8}")
    print(f"  {'-'*30}")
    for split in ("train", "valid", "test"):
        s = stats[split]
        print(f"  {split:<10} {s['images']:>8} {s['labels']:>8}")
    print(f"  {'-'*30}")
    print(f"  {'TOTAL':<10} {total_images:>8}")

    # Save to JSON
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  ✅ Stats saved to {STATS_FILE}")

    return stats


# ─── Step 6: Verify data.yaml ────────────────────────────────────────────────

def verify_yaml():
    """Check that data.yaml exists and matches the dataset."""
    yaml_path = BASE_DIR / "data.yaml"
    if yaml_path.exists():
        print(f"\n✅ data.yaml found at {yaml_path}")
        with open(yaml_path) as f:
            print("  Contents:")
            for line in f:
                print(f"    {line}", end="")
    else:
        print(f"\n⚠️  data.yaml not found! Creating a default one...")
        yaml_content = f"""path: {DATASET_DIR}
train: train/images
val:   valid/images
test:  test/images
nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
        with open(yaml_path, "w") as f:
            f.write(yaml_content)
        print(f"  ✅ data.yaml created at {yaml_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Prepare Bangladeshi Taka dataset for YOLOv8"
    )
    parser.add_argument("--roboflow-key", type=str, default=None,
                        help="Roboflow API key (optional)")
    parser.add_argument("--workspace", type=str, default="my-workspace",
                        help="Roboflow workspace name")
    parser.add_argument("--project", type=str, default="taka-detection",
                        help="Roboflow project name")
    parser.add_argument("--version", type=int, default=1,
                        help="Roboflow dataset version")
    parser.add_argument("--skip-split", action="store_true",
                        help="Skip splitting (dataset already split)")
    args = parser.parse_args()

    print("=" * 55)
    print("  Bangladeshi Taka Note Detection — Dataset Prep")
    print("=" * 55)

    # Step 1: Create structure
    create_structure()

    # Step 2: Download or organize
    downloaded = False
    if args.roboflow_key:
        downloaded = download_from_roboflow(
            args.roboflow_key, args.workspace, args.project, args.version
        )

    if not downloaded and not args.skip_split:
        print("\n💡 Manual mode: Place images in:")
        print(f"   {RAW_DIR}/<class_name>/images/*.jpg")
        print(f"   {RAW_DIR}/<class_name>/labels/*.txt")
        print("\n   Then re-run this script.\n")

        # Still try to organize if raw dir has data
        if RAW_DIR.exists() and any(RAW_DIR.iterdir()):
            flat_dir, counts = organize_manual_images()
            perform_split(flat_dir)
        else:
            print("  ⚠️  No raw images found. Skipping split.")

    # Step 5: Stats
    generate_stats()

    # Step 6: Verify YAML
    verify_yaml()

    print("\n🎉 Dataset preparation complete!\n")
    print("   Next step: python scripts/02_annotate_check.py")


if __name__ == "__main__":
    main()
