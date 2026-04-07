"""
04_evaluate.py
==============
Evaluate the trained YOLOv8 model on the test set.

Reports:
  - mAP@50 and mAP@50:95
  - Per-class precision, recall, and F1
  - Confusion matrix
  - Detection results on sample test images

Usage:
    python scripts/04_evaluate.py
    python scripts/04_evaluate.py --weights weights/best.pt --split test
    python scripts/04_evaluate.py --weights weights/best.pt --conf 0.5
"""

import sys
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.append(str(Path(__file__).parent))
from utils import (
    CLASS_NAMES, CLASS_COLORS, get_image_paths,
    print_metrics_table, draw_yolo_boxes, read_yolo_label
)

BASE_DIR     = Path(__file__).resolve().parent.parent
YAML_PATH    = BASE_DIR / "data.yaml"
WEIGHTS_DIR  = BASE_DIR / "weights"
RESULTS_DIR  = BASE_DIR / "sample_results"
RUNS_DIR     = BASE_DIR / "runs"


# ─── Arguments ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv8 model on Taka test dataset"
    )
    parser.add_argument("--weights", default="weights/best.pt",
                        help="Path to model weights")
    parser.add_argument("--split", default="test",
                        choices=["train", "valid", "test"],
                        help="Dataset split to evaluate on")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IoU threshold (default: 0.45)")
    parser.add_argument("--device", default="0",
                        help="Device: '0' for GPU, 'cpu' for CPU")
    parser.add_argument("--save-samples", type=int, default=9,
                        help="Number of sample detection images to save")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip saving plot images")
    return parser.parse_args()


# ─── Model Validation ────────────────────────────────────────────────────────

def run_validation(model, args):
    """Run model.val() on the specified split."""
    print(f"\n📊 Running validation on [{args.split}] split...")

    metrics = model.val(
        data=str(YAML_PATH),
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        plots=not args.no_plots,
        save_json=True,
        name=f"eval_{args.split}",
        project=str(RUNS_DIR / "eval"),
        verbose=True,
    )
    return metrics


# ─── Metrics Report ──────────────────────────────────────────────────────────

def report_metrics(metrics):
    """Extract and display metrics from validation results."""

    # Overall metrics
    overall = {
        "mAP @ IoU=0.50":        round(float(metrics.box.map50),  4),
        "mAP @ IoU=0.50:0.95":   round(float(metrics.box.map),    4),
        "Mean Precision":         round(float(metrics.box.mp),     4),
        "Mean Recall":            round(float(metrics.box.mr),     4),
    }
    print_metrics_table(overall, "Overall Test Set Metrics")

    # Per-class metrics
    print(f"  {'Class':<14} {'Precision':>10} {'Recall':>8} {'mAP@50':>8} {'mAP@50:95':>10}")
    print(f"  {'-'*54}")

    try:
        ap50    = metrics.box.ap50
        ap      = metrics.box.ap
        prec    = metrics.box.p
        rec     = metrics.box.r

        for i, cls_name in enumerate(CLASS_NAMES):
            p  = prec[i] if i < len(prec) else 0.0
            r  = rec[i]  if i < len(rec)  else 0.0
            m50 = ap50[i] if i < len(ap50) else 0.0
            m   = ap[i]   if i < len(ap)   else 0.0
            print(f"  {cls_name:<14} {p:>10.4f} {r:>8.4f} {m50:>8.4f} {m:>10.4f}")
    except Exception as e:
        print(f"  (Per-class breakdown unavailable: {e})")

    print(f"  {'-'*54}")
    return overall


# ─── Sample Detections ───────────────────────────────────────────────────────

def save_sample_detections(model, args, n=9):
    """Run inference on test images and save visual results."""
    print(f"\n🖼️  Generating {n} sample detection images...")

    test_img_dir = BASE_DIR / "dataset" / args.split / "images"
    images = get_image_paths(test_img_dir)

    if not images:
        print(f"  ⚠️  No images found in {test_img_dir}")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = images[:n]

    saved = 0
    for img_path in samples:
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )
        if results:
            out_path = RESULTS_DIR / f"detect_{img_path.stem}.jpg"
            annotated = results[0].plot()  # numpy BGR image
            cv2.imwrite(str(out_path), annotated)
            saved += 1

    print(f"  ✅ Saved {saved} detection images to {RESULTS_DIR}")


# ─── Plot: Per-class mAP Bar Chart ──────────────────────────────────────────

def plot_per_class_map(metrics, save_path):
    """Create a horizontal bar chart of per-class mAP@50."""
    try:
        ap50 = [float(v) for v in metrics.box.ap50]
    except Exception:
        print("  ⚠️  Cannot plot per-class mAP (data unavailable)")
        return

    n = min(len(ap50), len(CLASS_NAMES))
    names = CLASS_NAMES[:n]
    values = ap50[:n]

    colors = [c.lstrip("#") for c in CLASS_COLORS[:n]]
    rgb_colors = [(int(c[0:2], 16)/255, int(c[2:4], 16)/255, int(c[4:6], 16)/255)
                  for c in colors]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names, values, color=rgb_colors, edgecolor="white", height=0.6)

    for bar, val in zip(bars, values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_xlabel("mAP @ IoU=0.50", fontsize=12)
    ax.set_title("Per-Class mAP@50 — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.axvline(x=sum(values)/len(values), color="red", linestyle="--",
               alpha=0.7, label=f"Mean: {sum(values)/len(values):.3f}")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  📈 mAP chart saved to {save_path}")
    plt.close(fig)


# ─── Plot: Detection Sample Grid ─────────────────────────────────────────────

def plot_detection_grid(n_samples=9):
    """Display a grid of saved detection images."""
    saved_imgs = sorted(RESULTS_DIR.glob("detect_*.jpg"))[:n_samples]
    if not saved_imgs:
        return

    cols = 3
    rows = (len(saved_imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 5))
    fig.suptitle("Detection Results on Test Images", fontsize=16, fontweight="bold")
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, img_path in enumerate(saved_imgs):
        img = cv2.imread(str(img_path))
        if img is not None:
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[i].set_title(img_path.stem.replace("detect_", ""), fontsize=9)
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    out = RESULTS_DIR / "detection_grid.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  📸 Detection grid saved to {out}")
    plt.close(fig)
    return fig


# ─── Save Results JSON ───────────────────────────────────────────────────────

def save_results_json(overall_metrics, args):
    """Save evaluation results to a JSON file."""
    out = BASE_DIR / "evaluation_results.json"
    data = {
        "model_weights": str(args.weights),
        "split": args.split,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "metrics": {k: float(v) for k, v in overall_metrics.items()}
    }
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\n  💾 Results saved to {out}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 55)
    print("  Bangladeshi Taka — YOLOv8 Model Evaluation")
    print("=" * 55)

    # Check weights
    weights_path = BASE_DIR / args.weights if not Path(args.weights).is_absolute() else Path(args.weights)
    if not weights_path.exists():
        print(f"\n❌ Weights not found: {weights_path}")
        print("   Train first: python scripts/03_train.py")
        sys.exit(1)
    print(f"\n  Weights: {weights_path}")
    print(f"  Config:  {YAML_PATH}")
    print(f"  Split:   {args.split}")
    print(f"  Conf:    {args.conf}  |  IoU: {args.iou}")

    # Load model
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights_path))
        print("  ✅ Model loaded successfully")
    except Exception as e:
        print(f"  ❌ Failed to load model: {e}")
        sys.exit(1)

    # Validate
    metrics = run_validation(model, args)

    # Report
    overall = report_metrics(metrics)

    # Sample detections
    save_sample_detections(model, args, n=args.save_samples)

    # Plots
    if not args.no_plots:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        plot_per_class_map(metrics, RESULTS_DIR / "per_class_map.png")
        plot_detection_grid(n_samples=args.save_samples)

    # Save JSON
    save_results_json(overall, args)

    print("\n🎉 Evaluation complete!")
    print(f"   mAP@50:     {overall.get('mAP @ IoU=0.50', 'N/A')}")
    print(f"   mAP@50:95:  {overall.get('mAP @ IoU=0.50:0.95', 'N/A')}")
    print("\n   Next step: python scripts/05_inference.py --source <image>\n")


if __name__ == "__main__":
    main()
