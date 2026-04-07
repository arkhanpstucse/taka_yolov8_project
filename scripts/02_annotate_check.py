"""
02_annotate_check.py
====================
Validates all YOLO annotation files in the dataset.
Reports missing labels, invalid coordinates, and class ID errors.
Also generates a visual grid of annotated samples for review.

Usage:
    python scripts/02_annotate_check.py
    python scripts/02_annotate_check.py --split train --show-samples
"""

import sys
import argparse
import cv2
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).parent))
from utils import (
    read_yolo_label, draw_yolo_boxes, get_image_paths,
    plot_sample_grid, plot_class_distribution,
    CLASS_NAMES, CLASS_COLORS
)

BASE_DIR    = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"


# ─── Validation Functions ────────────────────────────────────────────────────

def validate_annotation(label_path, num_classes=len(CLASS_NAMES)):
    """
    Validate a single YOLO annotation file.

    Returns:
        dict with 'valid', 'errors', 'warnings', 'annotations'
    """
    result = {"valid": True, "errors": [], "warnings": [], "annotations": []}

    if not Path(label_path).exists():
        result["errors"].append("Label file not found")
        result["valid"] = False
        return result

    annotations = read_yolo_label(label_path)
    result["annotations"] = annotations

    if len(annotations) == 0:
        result["warnings"].append("Empty label file (no annotations)")

    for i, ann in enumerate(annotations):
        cls_id, cx, cy, w, h = ann

        # Class ID check
        if cls_id < 0 or cls_id >= num_classes:
            result["errors"].append(
                f"  Row {i}: Invalid class ID {cls_id} (valid: 0-{num_classes-1})"
            )
            result["valid"] = False

        # Coordinate range check
        for name, val in [("x_center", cx), ("y_center", cy),
                           ("width", w), ("height", h)]:
            if not (0.0 <= val <= 1.0):
                result["errors"].append(
                    f"  Row {i}: {name}={val:.4f} out of range [0,1]"
                )
                result["valid"] = False

        # Sensible size check
        if w <= 0 or h <= 0:
            result["errors"].append(f"  Row {i}: Zero or negative bbox size")
            result["valid"] = False
        if w < 0.01 or h < 0.01:
            result["warnings"].append(f"  Row {i}: Very small bbox (w={w:.4f}, h={h:.4f})")

    return result


def validate_split(split_name):
    """
    Validate all annotations in a dataset split.

    Returns:
        (n_ok, n_warn, n_error, missing_labels)
    """
    img_dir = DATASET_DIR / split_name / "images"
    lbl_dir = DATASET_DIR / split_name / "labels"

    if not img_dir.exists():
        print(f"  ⚠️  Split '{split_name}' not found at {img_dir}")
        return 0, 0, 0, []

    images = get_image_paths(img_dir)
    n_ok = n_warn = n_error = 0
    missing_labels = []
    all_errors = []

    for img_path in images:
        label_path = lbl_dir / (img_path.stem + ".txt")
        result = validate_annotation(label_path)

        if not label_path.exists():
            missing_labels.append(img_path.name)
            n_error += 1
        elif result["errors"]:
            n_error += 1
            for e in result["errors"]:
                all_errors.append((img_path.name, e))
        elif result["warnings"]:
            n_warn += 1
        else:
            n_ok += 1

    # Report
    print(f"\n  [{split_name.upper()}] {len(images)} images checked")
    print(f"    ✅ Valid:    {n_ok}")
    print(f"    ⚠️  Warnings: {n_warn}")
    print(f"    ❌ Errors:   {n_error}")

    if missing_labels:
        print(f"\n    Missing label files ({len(missing_labels)}):")
        for fname in missing_labels[:10]:
            print(f"      - {fname}")
        if len(missing_labels) > 10:
            print(f"      ... and {len(missing_labels) - 10} more")

    if all_errors:
        print(f"\n    Annotation errors:")
        for fname, err in all_errors[:10]:
            print(f"      [{fname}] {err}")
        if len(all_errors) > 10:
            print(f"      ... and {len(all_errors) - 10} more")

    return n_ok, n_warn, n_error, missing_labels


def check_image_integrity(split_name, max_check=50):
    """Check that image files are readable."""
    img_dir = DATASET_DIR / split_name / "images"
    images = get_image_paths(img_dir)[:max_check]
    corrupt = []

    for img_path in images:
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                corrupt.append(img_path.name)
        except Exception:
            corrupt.append(img_path.name)

    if corrupt:
        print(f"\n  ⚠️  Corrupt/unreadable images in {split_name}: {len(corrupt)}")
        for f in corrupt:
            print(f"    - {f}")
    else:
        print(f"  ✅ All images in {split_name} are readable")

    return corrupt


def count_annotations_per_class(split_name):
    """Count how many annotations exist per class in a split."""
    lbl_dir = DATASET_DIR / split_name / "labels"
    counts = [0] * len(CLASS_NAMES)

    if not lbl_dir.exists():
        return counts

    for lbl_file in lbl_dir.glob("*.txt"):
        anns = read_yolo_label(lbl_file)
        for ann in anns:
            cls_id = int(ann[0])
            if 0 <= cls_id < len(CLASS_NAMES):
                counts[cls_id] += 1

    return counts


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate YOLOv8 dataset annotations"
    )
    parser.add_argument("--split", default="all",
                        choices=["all", "train", "valid", "test"],
                        help="Which split to validate")
    parser.add_argument("--show-samples", action="store_true",
                        help="Display sample annotated images")
    parser.add_argument("--show-distribution", action="store_true",
                        help="Show class distribution chart")
    parser.add_argument("--n-samples", type=int, default=9,
                        help="Number of sample images to display")
    args = parser.parse_args()

    print("=" * 55)
    print("  Taka Dataset — Annotation Validation")
    print("=" * 55)
    print(f"  Dataset dir: {DATASET_DIR}")
    print(f"  Classes:     {len(CLASS_NAMES)} ({', '.join(CLASS_NAMES)})")

    splits = ["train", "valid", "test"] if args.split == "all" else [args.split]

    total_ok = total_warn = total_err = 0

    print("\n🔍 Validating annotations...")
    for split in splits:
        ok, warn, err, _ = validate_split(split)
        total_ok += ok
        total_warn += warn
        total_err += err

    # Overall summary
    print("\n" + "─" * 45)
    print("  OVERALL SUMMARY")
    print("─" * 45)
    print(f"  ✅ Valid:    {total_ok}")
    print(f"  ⚠️  Warnings: {total_warn}")
    print(f"  ❌ Errors:   {total_err}")
    print("─" * 45)

    # Image integrity check
    print("\n🖼️  Checking image integrity...")
    for split in splits:
        check_image_integrity(split)

    # Per-class annotation counts
    print("\n📊 Annotations per class:")
    print(f"\n  {'Class':<15} {'Train':>7} {'Valid':>7} {'Test':>7} {'Total':>7}")
    print(f"  {'-'*42}")
    grand_total = [0] * len(CLASS_NAMES)
    split_counts = {}
    for split in ("train", "valid", "test"):
        split_counts[split] = count_annotations_per_class(split)
        for i in range(len(CLASS_NAMES)):
            grand_total[i] += split_counts[split][i]

    for i, cls in enumerate(CLASS_NAMES):
        tr = split_counts.get("train", [0]*len(CLASS_NAMES))[i]
        va = split_counts.get("valid", [0]*len(CLASS_NAMES))[i]
        te = split_counts.get("test",  [0]*len(CLASS_NAMES))[i]
        tot = tr + va + te
        print(f"  {cls:<15} {tr:>7} {va:>7} {te:>7} {tot:>7}")
    print(f"  {'-'*42}")

    # Distribution chart
    if args.show_distribution:
        print("\n📈 Generating class distribution chart...")
        fig = plot_class_distribution(DATASET_DIR)
        if fig:
            out = BASE_DIR / "sample_results" / "class_distribution.png"
            fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"  Saved to {out}")
            plt.show()

    # Sample grid visualization
    if args.show_samples:
        for split in splits:
            img_dir = DATASET_DIR / split / "images"
            lbl_dir = DATASET_DIR / split / "labels"
            if img_dir.exists() and any(img_dir.iterdir()):
                print(f"\n🖼️  Showing {args.n_samples} samples from [{split}]...")
                fig = plot_sample_grid(
                    img_dir, lbl_dir,
                    n_samples=args.n_samples,
                    title=f"Annotated Samples — {split.upper()}"
                )
                if fig:
                    out = BASE_DIR / "sample_results" / f"samples_{split}.png"
                    fig.savefig(out, dpi=150, bbox_inches="tight")
                    print(f"  Saved to {out}")
                    plt.show()

    status = "✅ Ready for training!" if total_err == 0 else "❌ Fix errors before training."
    print(f"\n  {status}")
    print("\n  Next step: python scripts/03_train.py\n")


if __name__ == "__main__":
    main()
