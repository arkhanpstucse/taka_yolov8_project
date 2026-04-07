"""
06_export_model.py
==================
Export the trained YOLOv8 model to deployment formats.

Supported formats:
  - ONNX (cross-platform, ONNX Runtime)
  - TFLite (mobile/embedded, Android/iOS)
  - CoreML (Apple devices)
  - TensorRT (NVIDIA edge devices)
  - OpenVINO (Intel hardware)

Usage:
    python scripts/06_export_model.py
    python scripts/06_export_model.py --format onnx
    python scripts/06_export_model.py --format tflite --int8
    python scripts/06_export_model.py --format onnx tflite
"""

import sys
import argparse
import time
import shutil
from pathlib import Path

sys.path.append(str(Path(__file__).parent))
from utils import CLASS_NAMES

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"
EXPORT_DIR  = BASE_DIR / "weights" / "exported"

SUPPORTED_FORMATS = ["onnx", "tflite", "coreml", "engine", "openvino", "torchscript"]


# ─── Arguments ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 Taka model to deployment formats"
    )
    parser.add_argument("--weights", default="weights/best.pt",
                        help="Path to model weights (default: weights/best.pt)")
    parser.add_argument("--format", nargs="+", default=["onnx"],
                        choices=SUPPORTED_FORMATS,
                        help="Export format(s) (default: onnx)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Model input image size (default: 640)")
    parser.add_argument("--batch", type=int, default=1,
                        help="Batch size for export (default: 1)")
    parser.add_argument("--device", default="cpu",
                        help="Device for export (default: cpu)")
    parser.add_argument("--half", action="store_true",
                        help="FP16 quantization (GPU only)")
    parser.add_argument("--int8", action="store_true",
                        help="INT8 quantization (TFLite/TensorRT)")
    parser.add_argument("--dynamic", action="store_true",
                        help="Dynamic input axes (ONNX)")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="Simplify ONNX model (default: True)")
    return parser.parse_args()


# ─── Export Function ─────────────────────────────────────────────────────────

def export_model(model, fmt, args):
    """Export model to a specific format."""
    print(f"\n  📦 Exporting to {fmt.upper()}...")

    kwargs = dict(
        format=fmt,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    if fmt == "onnx":
        kwargs["simplify"] = args.simplify
        kwargs["dynamic"]  = args.dynamic
        kwargs["half"]     = args.half

    elif fmt == "tflite":
        kwargs["int8"] = args.int8
        kwargs["half"] = False  # TFLite uses int8 instead

    elif fmt == "engine":  # TensorRT
        kwargs["half"] = args.half
        kwargs["int8"] = args.int8

    t0 = time.time()
    try:
        export_path = model.export(**kwargs)
        elapsed = time.time() - t0
        print(f"  ✅ Exported in {elapsed:.1f}s → {export_path}")
        return export_path
    except Exception as e:
        print(f"  ❌ Export failed: {e}")
        return None


# ─── Benchmark ───────────────────────────────────────────────────────────────

def benchmark_onnx(onnx_path, imgsz=640, n_runs=50):
    """Benchmark ONNX model inference speed."""
    try:
        import onnxruntime as ort
        import numpy as np

        print(f"\n  ⏱️  Benchmarking ONNX (n={n_runs} runs)...")
        sess = ort.InferenceSession(str(onnx_path))
        input_name = sess.get_inputs()[0].name
        dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)

        # Warmup
        for _ in range(5):
            sess.run(None, {input_name: dummy})

        # Timed runs
        t0 = time.time()
        for _ in range(n_runs):
            sess.run(None, {input_name: dummy})
        avg_ms = (time.time() - t0) * 1000 / n_runs

        print(f"  Average inference: {avg_ms:.2f} ms/image ({1000/avg_ms:.1f} FPS)")
        return avg_ms

    except ImportError:
        print("  ⚠️  onnxruntime not installed. Skipping benchmark.")
        print("      Install: pip install onnxruntime")
        return None


# ─── Model Info ──────────────────────────────────────────────────────────────

def print_model_info(model):
    """Print model summary information."""
    print("\n📋 Model Information:")
    try:
        info = model.info()
    except Exception:
        pass

    print(f"  Classes ({len(CLASS_NAMES)}): {', '.join(CLASS_NAMES)}")
    print(f"  Framework: Ultralytics YOLOv8")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 55)
    print("  Bangladeshi Taka — Model Export")
    print("=" * 55)

    # Locate weights
    weights = (BASE_DIR / args.weights
               if not Path(args.weights).is_absolute()
               else Path(args.weights))

    if not weights.exists():
        print(f"\n❌ Weights not found: {weights}")
        print("   Train first: python scripts/03_train.py")
        sys.exit(1)

    print(f"\n  Weights:  {weights}")
    print(f"  Formats:  {', '.join(args.format)}")
    print(f"  Img size: {args.imgsz}")
    print(f"  Batch:    {args.batch}")
    if args.half:
        print("  Mode:     FP16 (half precision)")
    elif args.int8:
        print("  Mode:     INT8 (quantized)")
    else:
        print("  Mode:     FP32 (full precision)")

    # Load model
    try:
        from ultralytics import YOLO
        model = YOLO(str(weights))
        print_model_info(model)
    except ImportError:
        print("❌ Ultralytics not installed: pip install ultralytics")
        sys.exit(1)

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Export each format
    exported = {}
    for fmt in args.format:
        path = export_model(model, fmt, args)
        if path:
            exported[fmt] = path

            # Copy to export dir
            dst = EXPORT_DIR / Path(path).name
            try:
                shutil.copy2(path, dst)
                print(f"  📁 Copied to {dst}")
            except Exception:
                pass

            # Benchmark ONNX
            if fmt == "onnx":
                benchmark_onnx(path, args.imgsz)

    # Summary
    print("\n" + "=" * 55)
    print("  Export Summary")
    print("=" * 55)
    for fmt, path in exported.items():
        size_mb = Path(path).stat().st_size / 1e6
        print(f"  {fmt.upper():<12} {size_mb:>7.2f} MB  →  {path}")

    print("\n🎉 Export complete!")
    print(f"   Exported models saved to: {EXPORT_DIR}")

    # Usage tips
    if "onnx" in exported:
        print("\n💡 Run ONNX inference:")
        print("   pip install onnxruntime")
        print("   Then use scripts/05_inference.py with the .onnx file")

    if "tflite" in exported:
        print("\n💡 Deploy TFLite on Android/iOS:")
        print("   Use TensorFlow Lite Interpreter or ML Kit")

    print()


if __name__ == "__main__":
    main()
