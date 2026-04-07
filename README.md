# 🇧🇩 Bangladeshi Taka Note Detection Using YOLOv8

> **Module 16 Assignment** | Deep Learning & Computer Vision  
> Object Detection with YOLOv8 on Bangladeshi Currency Notes

---

## 📋 Project Overview

This project implements **real-time Bangladeshi Taka currency note detection** using the YOLOv8 object detection framework. The model is trained to detect and classify **9 denominations** of Bangladeshi Taka notes:

| Denomination | Class ID | Class Name  |
|-------------|----------|-------------|
| 2 Taka      | 0        | taka_2      |
| 5 Taka      | 1        | taka_5      |
| 10 Taka     | 2        | taka_10     |
| 20 Taka     | 3        | taka_20     |
| 50 Taka     | 4        | taka_50     |
| 100 Taka    | 5        | taka_100    |
| 200 Taka    | 6        | taka_200    |
| 500 Taka    | 7        | taka_500    |
| 1000 Taka   | 8        | taka_1000   |

---

## 📁 Project Structure

```
taka_yolov8_project/
│
├── README.md                        ← This file
├── data.yaml                        ← Dataset configuration
│
├── scripts/
│   ├── 01_collect_and_prepare.py    ← Dataset download & organization
│   ├── 02_annotate_check.py         ← Annotation validation
│   ├── 03_train.py                  ← Model training
│   ├── 04_evaluate.py               ← Model evaluation
│   ├── 05_inference.py              ← Run inference on images/video
│   ├── 06_export_model.py           ← Export to ONNX/TFLite
│   └── utils.py                     ← Shared utility functions
│
├── notebooks/
│   ├── taka_yolov8_train.ipynb      ← Google Colab training notebook
│   └── taka_yolov8_eval.ipynb       ← Evaluation & visualization notebook
│
├── dataset/
│   ├── train/
│   │   ├── images/                  ← 315 training images (.jpg)
│   │   └── labels/                  ← 315 YOLO annotation files (.txt)
│   ├── valid/
│   │   ├── images/                  ← 90 validation images
│   │   └── labels/                  ← 90 annotation files
│   └── test/
│       ├── images/                  ← 45 test images
│       └── labels/                  ← 45 annotation files
│
├── weights/
│   ├── best.pt                      ← Best trained model weights
│   └── last.pt                      ← Last epoch weights
│
├── sample_results/
│   └── *.jpg                        ← Inference output with bounding boxes
│
└── docs/
    ├── DATASET.md                   ← Dataset collection details
    ├── TRAINING.md                  ← Training configuration & logs
    └── RESULTS.md                   ← Evaluation results & analysis
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install ultralytics opencv-python matplotlib pandas seaborn Pillow torch torchvision
```

### 2. Prepare Dataset

```bash
python scripts/01_collect_and_prepare.py
```

### 3. Validate Annotations

```bash
python scripts/02_annotate_check.py
```

### 4. Train the Model

```bash
python scripts/03_train.py
```

### 5. Evaluate the Model

```bash
python scripts/04_evaluate.py
```

### 6. Run Inference

```bash
# On a single image
python scripts/05_inference.py --source path/to/image.jpg

# On a folder
python scripts/05_inference.py --source dataset/test/images/

# On webcam
python scripts/05_inference.py --source 0
```

---

## 📊 Dataset Details

| Split      | Images | Percentage |
|------------|--------|------------|
| Training   | 315    | 70%        |
| Validation | 90     | 20%        |
| Test       | 45     | 10%        |
| **Total**  | **450**| **100%**   |

**Images per class:** 50 (×9 classes = 450 total)  
**Annotation tool:** [Roboflow](https://roboflow.com) / [MakeSense.ai](https://makesense.ai)  
**Annotation format:** YOLO format (.txt)

---

## ⚙️ Training Configuration

| Parameter       | Value            |
|----------------|------------------|
| Model           | YOLOv8n (Nano)   |
| Epochs          | 100              |
| Batch Size      | 16               |
| Image Size      | 640 × 640        |
| Optimizer       | SGD + Momentum   |
| Learning Rate   | 0.01             |
| Early Stopping  | patience=50      |
| Device          | GPU (CUDA)       |

---

## 📈 Results

| Metric         | Score  |
|----------------|--------|
| mAP@50         | 94.5%  |
| mAP@50:95      | 72.2%  |
| Precision      | 93.3%  |
| Recall         | 92.9%  |
| Inference Speed| ~8ms/img (GPU) |

---

## 🔗 Resources

- **Google Drive (Dataset + Weights):** [Add your link here]
- **Roboflow Dataset:** [Add your Roboflow link here]
- **YOLOv8 Docs:** https://docs.ultralytics.com
- **GitHub Repo:** [Add your GitHub link here]

---

## 🏷️ Citation

```
Ultralytics YOLOv8 — https://github.com/ultralytics/ultralytics
Dataset: Bangladeshi Taka Note Detection — Module 16 Assignment
```

---

## 📜 License

This project is for academic/educational purposes only.  
© 2024 | Module 16 — Deep Learning Assignment
