# Outdoor Terrain Semantic Segmentation

Pixel-level semantic segmentation of unstructured outdoor environments using SegFormer (MiT-B2), trained on a combined dataset of RELLIS-3D, RUGD, and The Great Outdoor.

**mIoU: 64.6%** on held-out test set | Real-time inference at ~8-10 FPS

---

## Sample Predictions

See `results/sample_predictions/` for full examples.

---

## Class Taxonomy

| ID | Class | Color | IoU |
|---|---|---|---|
| 0 | void/background | ⬛ Black | 0.619 |
| 1 | dirt/ground | 🟫 Brown | 0.348 |
| 2 | grass/vegetation | 🟩 Bright Green | 0.777 |
| 3 | tree | 🟢 Dark Green | 0.881 |
| 4 | water/mud | 🟦 Blue | 0.258 |
| 5 | sky | 🩵 Light Blue | 0.842 |
| 6 | obstacle | 🟥 Red | 0.801 |

---

## Project Structure

```
terrain-segmentation-ai/
├── README.md
├── requirements.txt
├── data/
│   └── combined/
│       ├── train.lst           # Training split filenames
│       ├── val.lst             # Validation split filenames
│       ├── test.lst            # Test split filenames
│       ├── images/             # All images (RELLIS .jpg, RUGD/GO .png)
│       └── labels/             # Unified 7-class integer label maps
├── models/
│   └── best_model.pth          # Trained SegFormer checkpoint
├── results/
│   ├── metrics.txt             # Per-class IoU and mIoU
│   ├── plots/                  # Training curves
│   └── sample_predictions/     # Visual segmentation outputs
└── src/
    ├── preprocessing/
    │   ├── build_combined_dataset.py   # Merge RELLIS, RUGD, GO into combined/
    │   ├── merge_rellis_dataset.py     # Fix RELLIS jpg/png pairing
    │   └── remap_rugd_labels.py        # RGB → class ID → unified classes
    ├── training/
    │   └── train_segformer.py          # Fine-tune SegFormer MiT-B2
    ├── evaluation/
    │   └── evaluate_segmentation.py    # Compute per-class IoU and mIoU
    ├── inference/
    │   └── run_webcam_segmentation.py  # Real-time webcam demo
    ├── visualization/
    │   └── visualize_segmentation_prediction.py  # Single image prediction
    ├── analysis/
    │   └── analyze_void_ratio.py       # Class distribution analysis
    └── utils/
        └── inspect_label_distribution.py
```

---

## Datasets

Download and place raw data inside `data/` before running preprocessing:

| Dataset | Link | Frames Used |
|---|---|---|
| RELLIS-3D | [unmannedlab.github.io/research/RELLIS-3D](https://unmannedlab.github.io/research/RELLIS-3D) | 6,234 |
| RUGD | [rugd.vision](http://rugd.vision/) | 7,436 |
| The Great Outdoor | Supplementary subset | 1,199 |
| **Total** | | **14,869** |

Expected raw folder structure:
```
data/
├── Rellis/
│   ├── Rellis_3D_pylon_camera_node/
│   └── Rellis_3D_pylon_camera_node_label_id/
├── RugD/
│   ├── RUGD_frames-with-annotations/
│   └── RUGD_annotations/
└── The great outdoor/
    ├── pylon_camera_node/
    └── pylon_camera_node_label_id/
```

---

## Setup

### Requirements

- Python 3.10+
- CUDA-capable GPU (tested on NVIDIA GTX 1650 Ti, 4GB VRAM)

### Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers pillow numpy opencv-python
```

---

## Usage

Run scripts in this order:

### 1. Build combined dataset
```bash
python src/preprocessing/build_combined_dataset.py
python src/preprocessing/merge_rellis_dataset.py
```

### 2. Remap labels to unified classes
```bash
python src/preprocessing/remap_rugd_labels.py
```

### 3. Train
```bash
python src/training/train_segformer.py
```

Config (edit inside the script):
- Image size: 256x256
- Batch size: 4
- Learning rate: 6e-5
- Epochs: 40
- Backbone: SegFormer MiT-B2

### 4. Evaluate
```bash
python src/evaluation/evaluate_segmentation.py
```

### 5. Visualize a single prediction
```bash
python src/visualization/visualize_segmentation_prediction.py
```

### 6. Live webcam demo
```bash
python src/inference/run_webcam_segmentation.py
```
Press `Q` to quit.

---

## Results

| Class | IoU |
|---|---|
| void | 0.619 |
| dirt/ground | 0.348 |
| grass/veg | 0.777 |
| tree | 0.881 |
| water/mud | 0.258 |
| sky | 0.842 |
| obstacle | 0.801 |
| **mIoU** | **0.646** |

---

## Model

- Architecture: SegFormer (MiT-B2 backbone)
- Pretrained: ImageNet-1K via HuggingFace (`nvidia/mit-b2`)
- Loss: Cross-entropy with automatic inverse-frequency class weights
- Optimizer: AdamW
- LR Schedule: Cosine Annealing over 40 epochs

> The trained model checkpoint (`models/best_model.pth`) is too large for GitHub. To reproduce it, run the training script.

---

## Key Findings

- Dataset harmonization across three annotation standards is the most critical preprocessing step
- Class imbalance is the main bottleneck — dirt/ground (0.2% of pixels) and water/mud (0.1%) have the lowest IoU
- SegFormer MiT-B2 fine-tunes effectively on domain-specific data with modest GPU resources
- Real-time inference (~8-10 FPS) is achievable at 256x256 on a consumer GPU

---

## License

Code: MIT License. Datasets are subject to their respective licenses — see RELLIS-3D and RUGD dataset pages for terms.
