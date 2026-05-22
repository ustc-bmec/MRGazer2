# MRGazer2

**Hardware-free eye movement decoding from fMRI using dual-stream 
temporal encoding and cross-modal attention fusion.**

MRGazer2 is a deep learning framework that decodes multi-dimensional 
eye movement behaviors — including fixation/saccade classification, 
gaze coordinate regression, and blink state recognition — directly 
from fMRI slice-level signals, without requiring any eye-tracking 
hardware.

---

## Key Features

- **Sub-TR temporal resolution** (~100 ms) via slice-timing-based 
  re-indexing
- **Dual-stream architecture**: 3D-ViT for gaze tracking + 
  Longformer-BiLSTM for blink detection
- **Cross-modal attention fusion (CMAF)**: integrates 3D bounding-box 
  coordinates and phase-encoding direction as physical metadata
- **Individual-space decoding**: no atlas registration required
- **Supports HCP 7T** task-fMRI (MOVIE1–4) and resting-state (REST1) 
  data

---

## Repository Structure
```text
MRGazer2/
├── preprocessing/          # Eye region extraction & dataset generation
├── models/                 # Model definitions
│   ├── resnet_attention.py # Shared backbone (ResNet + CAM + PAM)
│   ├── dual_stream/        # Chapter 3: dual-stream framework
│   └── multimodal/         # Chapter 4: cross-modal attention fusion
├── training/               # Training scripts
├── evaluation/             # Metric computation scripts
├── visualization/          # Grad-CAM visualization
├── configs/                # Configuration files
└── requirements.txt
```
---

## Installation

```bash
git clone https://github.com/ustc-bmec/MRGazer2.git
cd MRGazer2
pip install -r requirements.txt
```

---

## Quick Start

### 1. Preprocessing

```bash
# Step 1: Extract eye regions from raw fMRI
python preprocessing/morphology_eye_extraction.py \
    --config configs/default_config.yaml

# Step 2: Generate h5 dataset with IJK→XYZ coordinate conversion
python preprocessing/generate_dataset_coord.py \
    --config configs/default_config.yaml

# Step 3: Merge single-TR samples into 3-TR sequences
python preprocessing/merge_three_trs.py \
    --config configs/default_config.yaml
```

### 2. Training

```bash
# Train the gaze tracking stream (3D-ViT + CMAF)
python training/train_multimodal.py \
    --config configs/default_config.yaml

# Train the blink detection stream (Longformer-BiLSTM)
python training/train_blink.py \
    --config configs/default_config.yaml
```

### 3. Evaluation

```bash
python evaluation/compute_metrics.py \
    --config configs/default_config.yaml

python evaluation/compute_metrics_blink.py \
    --config configs/default_config.yaml
```

### 4. Visualization

```bash
python visualization/gradcam_visualization.py \
    --config configs/default_config.yaml
```

---

## Data

This project uses the 
[Human Connectome Project (HCP) 7T dataset](https://www.humanconnectome.org/).

- **Task-fMRI**: MOVIE1–4 (352 sessions, 142 subjects after QC)
- **Resting-state**: REST1 (119 subjects)
- Eye-tracking labels provided by concurrent infrared eye-tracker

---

## Citation

If you find our work or code useful for your research, please cite our paper:

```bibtex
@article{mrgazer2_2026,
  title   = {MRGazer2: Hardware-free multi-dimensional eye movement decoding from fMRI via dual-stream temporal encoding and cross-modal attention fusion},
  author  = {Zhu, Tianyu and Hu, Rongjie and Ding, Yiwen and Wang, Yunfei and Yang, Sinan and Yu, Yueyi and Wang, Yanming and Zhou, Yifeng and Yang, Lizhuang  and Li, Hai and Liang, Zhen and Qiu, Bensheng and Wang, Xiaoxiao},
  journal = {Under Review},
  year    = {2026}
}
```

---

## License

Apache 2.0 License
