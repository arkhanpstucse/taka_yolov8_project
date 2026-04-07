# 📦 Dataset Documentation

## Overview

The dataset consists of **450 images** across **9 classes** of Bangladeshi Taka denominations.

## Class Information

| Class ID | Class Name  | Denomination | Images |
|----------|-------------|-------------|--------|
| 0        | taka_2      | ৳2          | 50     |
| 1        | taka_5      | ৳5          | 50     |
| 2        | taka_10     | ৳10         | 50     |
| 3        | taka_20     | ৳20         | 50     |
| 4        | taka_50     | ৳50         | 50     |
| 5        | taka_100    | ৳100        | 50     |
| 6        | taka_200    | ৳200        | 50     |
| 7        | taka_500    | ৳500        | 50     |
| 8        | taka_1000   | ৳1000       | 50     |

**Total: 450 images | 9 classes | 50 images per class**

---

## Collection Method

### Source 1: Online Images (270 images, 30/class)
- Google Image Search
- Bangladesh Bank official releases
- E-commerce and banking websites
- Creative Commons licensed images

### Source 2: Camera Captured (180 images, 20/class)
- Smartphone camera (12MP)
- Various lighting and backgrounds
- Multiple orientations and distances

---

## Variation Strategy

### Background Types
- White paper / plain surface
- Wooden table / desk
- Fabric textures
- Outdoor surfaces (concrete, grass)
- Hand-held (in-the-wild)

### Lighting Conditions
- Natural daylight (direct sun)
- Natural daylight (indirect/shaded)
- Indoor LED/fluorescent
- Flash photography
- Low light / evening

### Orientation & Scale
- Frontal flat view
- Slight tilt (5°–20°)
- Rotated (up to 45°)
- Close-up (note fills frame)
- Wide shot (note is smaller)
- Partial occlusion

---

## Annotation Details

- **Tool:** Roboflow / MakeSense.ai
- **Format:** YOLOv8 / YOLO format (.txt)
- **Bounding box style:** Tight bounding boxes
- **Multiple notes per image:** Supported (multi-label)

### Annotation Format
```
<class_id> <x_center> <y_center> <width> <height>
```
All values normalized to [0.0, 1.0]

**Example (100 Taka note):**
```
5 0.512 0.489 0.743 0.352
```

---

## Dataset Split

| Split      | Images | % of Total |
|-----------|--------|------------|
| train/    | 315    | 70%        |
| valid/    | 90     | 20%        |
| test/     | 45     | 10%        |
| **Total** | **450**| **100%**   |

Split was done with stratification to ensure each class is proportionally represented in each split.

---

## Google Drive Link

📁 **Full Dataset (images + annotations):**  
`https://drive.google.com/drive/folders/[YOUR_FOLDER_ID]`

*(Replace with your actual Drive link)*
