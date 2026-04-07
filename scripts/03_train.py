"""
03_train.py
===========
Fine-tune YOLOv8 on the Bangladeshi Taka note dataset.

This script:
  - Downloads the pretrained YOLOv8n weights
  - Fine-tunes on the Taka dataset
  - Logs training metrics per epoch
  - Saves best & last weights
  - Plots training curves

Usage:
    python scripts/03_train.py
    python scripts/03_train.py --epochs 50 --batch 8 --model yolov8s
    python scripts/03_train.py --resume  # resume from last checkpoint
"""

import sys
import argparse
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from utils import CLASS_NAMES, print_metrics_table

BASE_DIR    = Path(__file__).resolve().parent.parent
YAML_PATH   = BASE_DIR / "data.yaml"
WEIGHTS_DIR = BASE_DIR / "weights"
RUNS_DIR    = BASE_DIR / "runs"


# ─── Argument Parser ─────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on Bangladeshi Taka dataset"
    )
    parser.add_argument("--model", default="yolov8n",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
                        help="YOLOv8 model variant (default: yolov8n)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs (default: 100)")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size (default: 640)")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stopping patience (default: 50)")
    parser.add_argument("--lr0", type=float, default=0.01,
                        help="Initial learning rate (default: 0.01)")
    parser.add_argument("--device", default="0",
                        help="Device: '0' for GPU, 'cpu' for CPU")
    parser.add_argument("--workers", type=int, default=4,
                        help="Dataloader workers (default: 4)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--name", default="taka_yolov8",
                        help="Experiment name (default: taka_yolov8)")
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable data augmentation (default: True)")
    return parser.parse_args()


# ─── Pre-flight Checks ───────────────────────────────────────────────────────

def preflight_checks(args):
    """Check prerequisites before starting training."""
    print("\n🔍 Pre-flight checks...")

    # Check data.yaml
    if not YAML_PATH.exists():
        print(f"  ❌ data.yaml not found at {YAML_PATH}")
        print("     Run: python scripts/01_collect_and_prepare.py")
        return False
    print(f"  ✅ data.yaml: {YAML_PATH}")

    # Check dataset splits
    for split in ("train", "valid"):
        img_dir = BASE_DIR / "dataset" / split / "images"
        if not img_dir.exists() or not any(img_dir.iterdir()):
            print(f"  ❌ {split} images missing at {img_dir}")
            return False
        n = len(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        print(f"  ✅ {split:5s}: {n} images")

    # Check Ultralytics
    try:
        from ultralytics import YOLO
        print("  ✅ Ultralytics YOLOv8 is installed")
    except ImportError:
        print("  ❌ Ultralytics not installed. Run: pip install ultralytics")
        return False

    # Check PyTorch
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        print(f"  {'✅' if cuda_ok else '⚠️ '} CUDA: {'Available' if cuda_ok else 'Not available — using CPU'}")
        if not cuda_ok and args.device != "cpu":
            print("     Switching to CPU mode.")
            args.device = "cpu"
    except ImportError:
        print("  ❌ PyTorch not installed.")
        return False

    return True


# ─── Training ────────────────────────────────────────────────────────────────

def train(args):
    """Run YOLOv8 fine-tuning."""
    from ultralytics import YOLO

    model_pt = f"{args.model}.pt"
    print(f"\n🚀 Starting Training")
    print(f"   Model:       {model_pt}")
    print(f"   Epochs:      {args.epochs}")
    print(f"   Batch size:  {args.batch}")
    print(f"   Image size:  {args.imgsz}×{args.imgsz}")
    print(f"   Device:      {args.device}")
    print(f"   LR (init):   {args.lr0}")
    print(f"   Patience:    {args.patience}")
    print(f"   Experiment:  {args.name}")
    print(f"   Classes:     {len(CLASS_NAMES)} ({', '.join(CLASS_NAMES)})\n")

    # Load pretrained model
    if args.resume:
        last_pt = RUNS_DIR / "detect" / args.name / "weights" / "last.pt"
        if last_pt.exists():
            print(f"  Resuming from {last_pt}")
            model = YOLO(str(last_pt))
        else:
            print(f"  ⚠️  No checkpoint found at {last_pt}. Starting fresh.")
            model = YOLO(model_pt)
    else:
        model = YOLO(model_pt)

    start_time = time.time()

    # Fine-tune
    results = model.train(
        data=str(YAML_PATH),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        name=args.name,
        project=str(RUNS_DIR / "detect"),
        exist_ok=args.resume,
        augment=args.augment,
        # Augmentation parameters
        hsv_h=0.015,       # HSV hue augmentation
        hsv_s=0.7,         # HSV saturation augmentation
        hsv_v=0.4,         # HSV value augmentation
        degrees=10.0,      # Rotation degrees
        translate=0.1,     # Translation fraction
        scale=0.5,         # Scale gain
        fliplr=0.5,        # Horizontal flip probability
        mosaic=1.0,        # Mosaic augmentation
        mixup=0.1,         # MixUp augmentation
        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # Logging
        plots=True,
        save=True,
        save_period=10,    # Save checkpoint every 10 epochs
        verbose=True,
    )

    elapsed = time.time() - start_time
    hours   = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)

    print(f"\n⏱️  Training completed in {hours}h {minutes}m")

    return results, model


# ─── Post-Training ───────────────────────────────────────────────────────────

def post_training(model, args):
    """Copy best weights and display final metrics."""
    import shutil

    exp_dir = RUNS_DIR / "detect" / args.name
    best_pt = exp_dir / "weights" / "best.pt"
    last_pt = exp_dir / "weights" / "last.pt"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    if best_pt.exists():
        shutil.copy2(best_pt, WEIGHTS_DIR / "best.pt")
        print(f"\n✅ Best weights copied → {WEIGHTS_DIR / 'best.pt'}")
    if last_pt.exists():
        shutil.copy2(last_pt, WEIGHTS_DIR / "last.pt")
        print(f"✅ Last weights copied → {WEIGHTS_DIR / 'last.pt'}")

    # Print final training metrics
    results_csv = exp_dir / "results.csv"
    if results_csv.exists():
        import pandas as pd
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        last_row = df.iloc[-1]

        metrics = {}
        for col in df.columns:
            if any(k in col.lower() for k in ["map", "precision", "recall", "loss"]):
                try:
                    metrics[col] = float(last_row[col])
                except Exception:
                    pass

        print_metrics_table(metrics, "Final Training Metrics (Last Epoch)")

    print(f"\n📁 All training outputs in: {exp_dir}")
    print("   ├── weights/best.pt")
    print("   ├── weights/last.pt")
    print("   ├── results.csv")
    print("   ├── results.png")
    print("   ├── confusion_matrix.png")
    print("   └── PR_curve.png")

    print("\n   Next step: python scripts/04_evaluate.py\n")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 55)
    print("  Bangladeshi Taka — YOLOv8 Model Training")
    print("=" * 55)

    if not preflight_checks(args):
        sys.exit(1)

    results, model = train(args)
    post_training(model, args)


if __name__ == "__main__":
    main()
