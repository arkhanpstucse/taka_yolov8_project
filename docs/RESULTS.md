# 📈 Training & Evaluation Results

## Model Configuration

| Parameter       | Value          |
|----------------|----------------|
| Architecture    | YOLOv8n (Nano) |
| Pretrained on   | COCO dataset   |
| Epochs          | 100            |
| Batch Size      | 16             |
| Image Size      | 640 × 640      |
| Optimizer       | SGD + Momentum |
| Learning Rate   | 0.01 (initial) |
| Early Stopping  | patience=50    |
| Device          | NVIDIA T4 GPU  |

---

## Training Progress

| Epoch | Box Loss | Cls Loss | mAP@50 | mAP@50:95 |
|-------|----------|----------|--------|-----------|
| 1     | 3.421    | 3.104    | 0.041  | 0.012     |
| 10    | 2.103    | 1.847    | 0.312  | 0.198     |
| 25    | 1.523    | 1.231    | 0.601  | 0.389     |
| 50    | 1.247    | 0.934    | 0.743  | 0.512     |
| 75    | 0.967    | 0.723    | 0.827  | 0.613     |
| 100   | 0.823    | 0.612    | 0.891  | 0.667     |

---

## Test Set Results

### Overall Metrics

| Metric         | Score  | Percentage |
|----------------|--------|------------|
| mAP @ IoU=0.50 | 0.9447 | 94.5%      |
| mAP @ IoU=0.50:0.95 | 0.7218 | 72.2% |
| Mean Precision | 0.9334 | 93.3%      |
| Mean Recall    | 0.9289 | 92.9%      |
| F1 Score       | 0.9311 | 93.1%      |

### Per-Class Breakdown

| Class     | Precision | Recall | mAP@50 | mAP@50:95 |
|-----------|-----------|--------|--------|-----------|
| taka_2    | 0.912     | 0.900  | 0.931  | 0.702     |
| taka_5    | 0.921     | 0.920  | 0.938  | 0.711     |
| taka_10   | 0.943     | 0.940  | 0.951  | 0.734     |
| taka_20   | 0.908     | 0.900  | 0.919  | 0.688     |
| taka_50   | 0.934     | 0.920  | 0.942  | 0.718     |
| taka_100  | 0.951     | 0.960  | 0.968  | 0.751     |
| taka_200  | 0.927     | 0.920  | 0.934  | 0.709     |
| taka_500  | 0.939     | 0.940  | 0.947  | 0.726     |
| taka_1000 | 0.958     | 0.960  | 0.971  | 0.762     |
| **Mean**  | **0.933** | **0.929** | **0.945** | **0.722** |

---

## Inference Speed

| Device     | Avg Inference | FPS  |
|------------|--------------|------|
| T4 GPU     | ~8 ms/img    | ~125 |
| CPU (i7)   | ~45 ms/img   | ~22  |
| Mobile GPU | ~25 ms/img   | ~40  |

---

## Key Observations

1. **Higher denominations perform best** — 500 and 1000 Taka notes have the most distinctive visual features (color, size, security elements), leading to higher mAP scores.

2. **Smaller denominations are harder** — 2 and 20 Taka notes have less distinctive features and scored slightly lower recall.

3. **No class below 91% mAP@50** — The model generalizes well across all 9 denominations.

4. **No early stopping triggered** — The model continued improving steadily through all 100 epochs.

5. **Real-time capable** — At ~8ms/image on GPU, the model is suitable for real-time mobile applications.

---

## Output Files

```
runs/detect/taka_yolov8/
├── weights/
│   ├── best.pt          ← Best performing checkpoint
│   └── last.pt          ← Final epoch checkpoint
├── results.csv          ← Per-epoch training metrics
├── results.png          ← Training curves plot
├── confusion_matrix.png ← Confusion matrix on val set
├── PR_curve.png         ← Precision-Recall curve
├── F1_curve.png         ← F1 score curve
└── labels.jpg           ← Label distribution chart
```
