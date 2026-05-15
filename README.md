# 🚦 4-Class Traffic Detection — YOLOv8 (Local CUDA Training)

Detect **truck · green light · stop sign · speed limit 50** in real time.  
Filtered from the 23-class Kaggle Traffic Violation Detection dataset.

---

## 📁 Project Structure

```
traffic4class_project/
│
├── NoteBook.ipynb          ← Main notebook (download → filter → train → evaluate)
├── filter_dataset.py       ← Standalone dataset filter script
├── realtime_detection.py   ← Live webcam / video inference
├── data.yaml               ← Reference YAML (auto-generated into dataset folder)
└── README.md               ← This file
```

After running the notebook, these folders are created automatically:

```
raw_dataset/                ← Original 23-class Kaggle download
yolo_dataset_4class/        ← Filtered 4-class dataset (YOLO format)
│   ├── images/train/
│   ├── images/val/
│   ├── images/test/
│   ├── labels/train/
│   ├── labels/val/
│   ├── labels/test/
│   └── data.yaml           ← Used for training
traffic_detection_4class/   ← Training runs & weights
│   ├── config_A_nano_4cls/weights/best.pt
│   └── config_B_small_4cls/weights/best.pt
```

---

## 🗂️ Class Mapping

| New ID | Class Name     | Original ID (23-class dataset) |
|:------:|----------------|:------------------------------:|
| 0      | truck          | 2                              |
| 1      | green light    | 6                              |
| 2      | stop sign      | 7                              |
| 3      | speed limit 50 | 13                             |

---

## ⚙️ Requirements

### Hardware
- NVIDIA GPU with CUDA support (≥ 4 GB VRAM for nano, ≥ 6 GB for small)
- 16 GB RAM recommended

### Software
```bash
# Python 3.9+
pip install "numpy<2" ultralytics kaggle opencv-python matplotlib pillow tqdm albumentations pyyaml
```

> **CUDA check:** After installing PyTorch, verify with:
> ```python
> import torch; print(torch.cuda.is_available())
> ```
> If `False`, install the CUDA-enabled PyTorch build from https://pytorch.org/get-started/locally/

---

## 🚀 Quick Start

### Step 1 — Kaggle API Key
1. Go to https://www.kaggle.com/settings → API → **Create New Token**
2. Place `kaggle.json` at `~/.kaggle/kaggle.json` (Linux/Mac) or `%USERPROFILE%\.kaggle\kaggle.json` (Windows)

### Step 2 — Run the Notebook
Open `NoteBook.ipynb` in Jupyter and run all cells **top to bottom**.

The notebook handles everything:
1. Installs dependencies & verifies CUDA
2. Downloads the raw 23-class dataset via Kaggle API
3. Filters to 4 classes + remaps IDs + splits train/val/test
4. Exploratory data analysis & augmentation preview
5. Trains YOLOv8 Nano (fast) and YOLOv8 Small (accurate)
6. Evaluates on test set + plots training curves + visual predictions
7. Benchmarks GPU inference speed

### Alternative — Run filter script directly (if you already have the dataset)
```bash
python filter_dataset.py --raw_dir ./raw_dataset --out_dir ./yolo_dataset_4class
```

---

## 🎥 Real-Time Detection

After training, run the live detector:

```bash
# Webcam
python realtime_detection.py

# Video file
python realtime_detection.py --source path/to/video.mp4

# Specify custom weights
python realtime_detection.py --weights traffic_detection_4class/config_B_small_4cls/weights/best.pt

# Force CPU (if no GPU)
python realtime_detection.py --device cpu
```

**Controls:**
- **Confidence slider** — adjust detection threshold live (0–95%)
- **Q** — quit

---

## 🏋️ Training Parameters

| Parameter       | YOLOv8 Nano    | YOLOv8 Small   |
|-----------------|:--------------:|:--------------:|
| Weights         | yolov8n.pt     | yolov8s.pt     |
| Epochs          | 50             | 50             |
| Batch size      | 16             | 8              |
| Image size      | 640            | 640            |
| Optimizer       | AdamW          | AdamW          |
| LR₀             | 0.001          | 0.0005         |
| Patience        | 15             | 15             |
| Device          | CUDA GPU 0     | CUDA GPU 0     |

> **Out of VRAM?** Reduce batch size: `batch=8` for nano, `batch=4` for small.

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| `CUDA not available` | Install CUDA PyTorch from pytorch.org |
| `CUDA out of memory` | Lower `batch` size in training cells |
| `kaggle: command not found` | `pip install kaggle` |
| `403 Forbidden` on Kaggle download | Accept dataset terms on Kaggle website first |
| `No valid pairs found` | Check `--raw_dir` path points to folder with `.jpg` + `.txt` files |
| Weights not found in realtime script | Run training notebook first (Steps 6–7) |

---

## 📊 Expected Results (typical, depends on your GPU + dataset size)

| Model        | mAP50 | mAP50-95 | FPS (RTX 3060) |
|--------------|:-----:|:--------:|:--------------:|
| YOLOv8 Nano  | ~0.82 | ~0.55    | ~120 FPS       |
| YOLOv8 Small | ~0.88 | ~0.62    | ~80 FPS        |

---

## 📄 Dataset Source

[Traffic Violation Detection Dataset — Kaggle](https://www.kaggle.com/datasets/guisahanes/traffic-violation-detection-dataset)  
Original: 23 classes, ~6,700+ annotated images  
This project: 4 classes (filtered subset)
