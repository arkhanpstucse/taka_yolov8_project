"""
utils.py — Shared utility functions for Taka YOLOv8 project
============================================================
Contains helpers for visualization, file I/O, and dataset utilities.
"""

import os
import shutil
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from PIL import Image


# ─── Class Configuration ────────────────────────────────────────────────────

CLASS_NAMES = [
    "taka_2", "taka_5", "taka_10", "taka_20", "taka_50",
    "taka_100", "taka_200", "taka_500", "taka_1000"
]

CLASS_COLORS = [
    "#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#1abc9c",
    "#3498db", "#9b59b6", "#34495e", "#e91e63"
]

DENOMINATIONS = [2, 5, 10, 20, 50, 100, 200, 500, 1000]


# ─── File & Directory Utilities ──────────────────────────────────────────────

def ensure_dirs(*paths):
    """Create directories if they don't exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def count_files(directory, extension=".jpg"):
    """Count files with a given extension in a directory."""
    return len(list(Path(directory).glob(f"*{extension}")))


def get_image_paths(directory, extensions=(".jpg", ".jpeg", ".png")):
    """Return all image paths from a directory."""
    paths = []
    for ext in extensions:
        paths.extend(Path(directory).glob(f"*{ext}"))
    return sorted(paths)


def copy_files(src_list, dst_dir):
    """Copy a list of files to a destination directory."""
    ensure_dirs(dst_dir)
    for f in src_list:
        shutil.copy2(f, dst_dir)


# ─── YOLO Annotation Utilities ───────────────────────────────────────────────

def read_yolo_label(label_path):
    """
    Read a YOLO .txt annotation file.

    Returns:
        list of [class_id, x_center, y_center, width, height]
    """
    annotations = []
    if not Path(label_path).exists():
        return annotations
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                bbox = list(map(float, parts[1:]))
                annotations.append([cls_id] + bbox)
    return annotations


def write_yolo_label(label_path, annotations):
    """
    Write annotations to a YOLO .txt file.

    Args:
        label_path: output file path
        annotations: list of [class_id, x_center, y_center, width, height]
    """
    with open(label_path, "w") as f:
        for ann in annotations:
            line = f"{int(ann[0])} {ann[1]:.6f} {ann[2]:.6f} {ann[3]:.6f} {ann[4]:.6f}\n"
            f.write(line)


def yolo_to_pixel(bbox, img_w, img_h):
    """
    Convert YOLO normalized bbox to pixel coordinates.

    Returns:
        (x1, y1, x2, y2) in pixel coordinates
    """
    cx, cy, w, h = bbox
    x1 = int((cx - w / 2) * img_w)
    y1 = int((cy - h / 2) * img_h)
    x2 = int((cx + w / 2) * img_w)
    y2 = int((cy + h / 2) * img_h)
    return x1, y1, x2, y2


# ─── Visualization ───────────────────────────────────────────────────────────

def draw_yolo_boxes(image_path, label_path, class_names=CLASS_NAMES,
                    class_colors=CLASS_COLORS):
    """
    Draw YOLO bounding boxes on an image.

    Returns:
        annotated numpy image array (BGR)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    h, w = img.shape[:2]
    annotations = read_yolo_label(label_path)

    for ann in annotations:
        cls_id = int(ann[0])
        x1, y1, x2, y2 = yolo_to_pixel(ann[1:], w, h)

        # Convert hex color to BGR
        hex_color = class_colors[cls_id % len(class_colors)].lstrip("#")
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        color = (b, g, r)

        # Draw rectangle and label
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return img


def plot_sample_grid(image_dir, label_dir, class_names=CLASS_NAMES,
                     n_samples=9, figsize=(15, 15), title="Dataset Samples"):
    """
    Plot a grid of annotated sample images.
    """
    image_paths = get_image_paths(image_dir)
    if not image_paths:
        print(f"No images found in {image_dir}")
        return

    samples = random.sample(image_paths, min(n_samples, len(image_paths)))
    cols = 3
    rows = (len(samples) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    axes = axes.flatten() if rows > 1 else [axes] if cols == 1 else axes.flatten()

    for i, img_path in enumerate(samples):
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        try:
            img = draw_yolo_boxes(img_path, label_path, class_names)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img_rgb)
            axes[i].set_title(img_path.name, fontsize=8)
        except Exception as e:
            axes[i].set_title(f"Error: {e}", fontsize=8)
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    return fig


def plot_class_distribution(dataset_dir, splits=("train", "valid", "test"),
                             class_names=CLASS_NAMES):
    """
    Bar chart showing per-class distribution across dataset splits.
    """
    counts = {s: [0] * len(class_names) for s in splits}

    for split in splits:
        label_dir = Path(dataset_dir) / split / "labels"
        if not label_dir.exists():
            continue
        for lf in label_dir.glob("*.txt"):
            anns = read_yolo_label(lf)
            for ann in anns:
                cls_id = int(ann[0])
                if cls_id < len(class_names):
                    counts[split][cls_id] += 1

    x = np.arange(len(class_names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, split in enumerate(splits):
        ax.bar(x + i * width, counts[split], width, label=split.capitalize())

    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Annotations")
    ax.set_title("Class Distribution Across Dataset Splits")
    ax.set_xticks(x + width)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


# ─── Dataset Split ───────────────────────────────────────────────────────────

def split_dataset(source_dir, output_dir, train=0.7, val=0.2, test=0.1, seed=42):
    """
    Split a flat dataset (images + labels) into train/valid/test.

    Args:
        source_dir: folder containing images/ and labels/ subdirs
        output_dir: where to write split dataset
        train/val/test: split ratios (must sum to 1.0)
    """
    assert abs(train + val + test - 1.0) < 1e-6, "Ratios must sum to 1.0"

    images = sorted((Path(source_dir) / "images").glob("*.jpg"))
    random.seed(seed)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train)
    n_val = int(n * val)

    splits = {
        "train": images[:n_train],
        "valid": images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:]
    }

    for split_name, split_images in splits.items():
        img_out = Path(output_dir) / split_name / "images"
        lbl_out = Path(output_dir) / split_name / "labels"
        ensure_dirs(img_out, lbl_out)

        for img_path in split_images:
            shutil.copy2(img_path, img_out / img_path.name)
            label_path = Path(source_dir) / "labels" / (img_path.stem + ".txt")
            if label_path.exists():
                shutil.copy2(label_path, lbl_out / label_path.name)

        print(f"  {split_name:6s}: {len(split_images)} images")

    print(f"\nDataset split complete → {output_dir}")
    return splits


# ─── Metrics Display ─────────────────────────────────────────────────────────

def print_metrics_table(metrics_dict, title="Evaluation Metrics"):
    """Pretty-print a metrics dictionary as a table."""
    print(f"\n{'='*45}")
    print(f"  {title}")
    print(f"{'='*45}")
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            print(f"  {k:<25} {v:.4f}")
        else:
            print(f"  {k:<25} {v}")
    print(f"{'='*45}\n")


if __name__ == "__main__":
    print("✅ utils.py loaded successfully")
    print(f"   Classes: {CLASS_NAMES}")
