"""
05_inference.py
===============
Run inference on images, video, or webcam using the trained YOLOv8 model.

Usage:
    # Single image
    python scripts/05_inference.py --source photo.jpg

    # Folder of images
    python scripts/05_inference.py --source dataset/test/images/

    # Video file
    python scripts/05_inference.py --source video.mp4

    # Webcam (real-time)
    python scripts/05_inference.py --source 0

    # URL
    python scripts/05_inference.py --source https://example.com/banknote.jpg
"""

import sys
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).parent))
from utils import CLASS_NAMES, CLASS_COLORS

BASE_DIR    = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"
OUTPUT_DIR  = BASE_DIR / "sample_results" / "inference"


# ─── Configuration ───────────────────────────────────────────────────────────

DEFAULT_WEIGHTS = WEIGHTS_DIR / "best.pt"
FONT            = cv2.FONT_HERSHEY_SIMPLEX


# ─── Arguments ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Bangladeshi Taka Note Detector — Inference"
    )
    parser.add_argument("--source", required=True,
                        help="Image path, folder, video file, or '0' for webcam")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                        help="Model weights path (default: weights/best.pt)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Confidence threshold (default: 0.5)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IoU NMS threshold (default: 0.45)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (default: 640)")
    parser.add_argument("--device", default="0",
                        help="Device: '0' for GPU, 'cpu' for CPU")
    parser.add_argument("--save", action="store_true", default=True,
                        help="Save output images (default: True)")
    parser.add_argument("--show", action="store_true",
                        help="Display results in a window")
    parser.add_argument("--no-save", dest="save", action="store_false",
                        help="Do not save output images")
    parser.add_argument("--show-conf", action="store_true", default=True,
                        help="Show confidence score on label (default: True)")
    parser.add_argument("--line-width", type=int, default=2,
                        help="Bounding box line width (default: 2)")
    return parser.parse_args()


# ─── Detection Result Drawing ────────────────────────────────────────────────

def draw_detections(img, results, class_names=CLASS_NAMES,
                    class_colors=CLASS_COLORS, show_conf=True, line_width=2):
    """
    Draw bounding boxes and labels on image from YOLO results.

    Returns:
        annotated image (BGR numpy array)
    """
    h, w = img.shape[:2]

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            # Coordinates (xyxy format)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            # Color
            hex_c = class_colors[cls_id % len(class_colors)].lstrip("#")
            r, g, b = tuple(int(hex_c[i:i+2], 16) for i in (0, 2, 4))
            color = (b, g, r)  # BGR

            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

            # Build label
            cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            label = f"{cls_name} {conf:.2f}" if show_conf else cls_name

            # Label background
            (tw, th), baseline = cv2.getTextSize(label, FONT, 0.6, 2)
            bg_y1 = max(y1 - th - 8, 0)
            cv2.rectangle(img, (x1, bg_y1), (x1 + tw + 6, y1), color, -1)
            cv2.putText(img, label, (x1 + 3, y1 - 4),
                        FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    return img


def add_info_overlay(img, n_detections, fps=None):
    """Add a semi-transparent info bar at the top of the image."""
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], 38), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    info = f"Detections: {n_detections}"
    if fps:
        info += f"  |  FPS: {fps:.1f}"
    info += "  |  Bangladeshi Taka Detector"

    cv2.putText(img, info, (8, 25), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ─── Single Image Inference ──────────────────────────────────────────────────

def infer_image(model, img_path, args, output_dir=None):
    """Run inference on a single image."""
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"  ⚠️  Cannot read image: {img_path}")
        return None

    t0 = time.time()
    results = model.predict(
        source=str(img_path),
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )
    ms = (time.time() - t0) * 1000

    annotated = draw_detections(
        img.copy(), results,
        show_conf=args.show_conf,
        line_width=args.line_width
    )

    n_det = sum(len(r.boxes) for r in results if r.boxes)
    annotated = add_info_overlay(annotated, n_det)

    # Print detections
    print(f"  [{Path(img_path).name}]  {n_det} detection(s)  ({ms:.1f} ms)")
    for result in results:
        if result.boxes:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                print(f"    → {cls_name} ({conf:.3f})  bbox=[{x1},{y1},{x2},{y2}]")

    # Save
    if args.save and output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"det_{Path(img_path).name}"
        cv2.imwrite(str(out_path), annotated)

    # Show
    if args.show:
        cv2.imshow("Taka Detector", annotated)
        cv2.waitKey(0)

    return annotated


# ─── Folder Inference ────────────────────────────────────────────────────────

def infer_folder(model, folder_path, args):
    """Run inference on all images in a folder."""
    folder = Path(folder_path)
    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(folder.glob(ext))

    if not images:
        print(f"  No images found in {folder}")
        return

    print(f"\n🗂️  Processing {len(images)} images from {folder}...")
    output_dir = OUTPUT_DIR / folder.name

    for img_path in sorted(images):
        infer_image(model, img_path, args, output_dir)

    print(f"\n✅ Done. Results saved to {output_dir}")


# ─── Video Inference ─────────────────────────────────────────────────────────

def infer_video(model, video_path, args):
    """Run inference on a video file."""
    cap = cv2.VideoCapture(video_path if video_path != "0" else 0)
    if not cap.isOpened():
        print(f"  ❌ Cannot open video: {video_path}")
        return

    # Video writer
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    source_name = "webcam" if video_path == "0" else Path(video_path).stem
    out_path = OUTPUT_DIR / f"det_{source_name}.mp4"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    writer = None
    if args.save and video_path != "0":
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (w, h))

    print(f"\n🎬 Processing video: {video_path}")
    if total > 0:
        print(f"   Frames: {total}  |  FPS: {fps_in:.1f}  |  Resolution: {w}×{h}")

    frame_count = 0
    fps_display = 0.0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        results = model.predict(
            source=frame,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        elapsed = time.time() - t0
        fps_display = 0.9 * fps_display + 0.1 * (1.0 / max(elapsed, 1e-6))

        annotated = draw_detections(frame.copy(), results,
                                    show_conf=args.show_conf,
                                    line_width=args.line_width)
        n_det = sum(len(r.boxes) for r in results if r.boxes)
        annotated = add_info_overlay(annotated, n_det, fps=fps_display)

        if writer:
            writer.write(annotated)

        if args.show:
            cv2.imshow("Taka Detector — Video", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("  Stopped by user.")
                break

        frame_count += 1
        if frame_count % 30 == 0:
            progress = f"{frame_count}/{total}" if total > 0 else str(frame_count)
            print(f"  Frame {progress}  |  FPS: {fps_display:.1f}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n✅ Video inference complete. {frame_count} frames processed.")
    if writer:
        print(f"   Output saved to {out_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    print("=" * 55)
    print("  Bangladeshi Taka Note Detector — Inference")
    print("=" * 55)

    # Load model
    weights = Path(args.weights) if Path(args.weights).is_absolute() else BASE_DIR / args.weights
    if not weights.exists():
        print(f"\n❌ Weights not found: {weights}")
        print("   Train first: python scripts/03_train.py")
        sys.exit(1)

    try:
        from ultralytics import YOLO
        model = YOLO(str(weights))
        print(f"\n  ✅ Model: {weights.name}")
        print(f"  Conf threshold: {args.conf}")
        print(f"  IoU threshold:  {args.iou}")
        print(f"  Image size:     {args.imgsz}")
        print(f"  Device:         {args.device}")
    except Exception as e:
        print(f"  ❌ Could not load model: {e}")
        sys.exit(1)

    source = args.source
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Route to correct inference mode
    if source == "0" or (Path(source).exists() and Path(source).suffix.lower() in
                         (".mp4", ".avi", ".mov", ".mkv", ".webm")):
        infer_video(model, source, args)
    elif Path(source).is_dir():
        infer_folder(model, source, args)
    elif Path(source).exists():
        print(f"\n🔍 Inferring on: {source}")
        infer_image(model, source, args, OUTPUT_DIR)
        if args.save:
            print(f"\n✅ Saved to {OUTPUT_DIR}")
    else:
        # Try as URL
        print(f"\n🌐 Trying URL: {source}")
        results = model.predict(
            source=source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            save=args.save,
            project=str(OUTPUT_DIR),
            verbose=True,
        )

    cv2.destroyAllWindows()
    print("\n✅ Inference complete.\n")


if __name__ == "__main__":
    main()
