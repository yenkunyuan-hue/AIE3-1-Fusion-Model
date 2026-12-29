# AIE3-1 Fusion Model

Multimodal underwater object detection models for optical–sonar fusion, developed as part of the AIE3-1 project. The repository provides the core PyTorch architecture for **feature-level fusion** (a dual-branch Faster R-CNN with cross-attention and CBAM) together with an environment-aware **decision-level weight regressor** that predicts optical modality reliability from water turbidity and illumination.

> **Repository status (Slurm migration in progress):** This repository currently contains the core model definitions, attention modules, and decision-level weight regressor. The main end-to-end training, evaluation, and inference scripts—together with their Slurm `sbatch` job files and ablation experiment configurations—currently reside on our Slurm HPC cluster and will be cleaned up, consolidated, and uploaded here in subsequent updates.

---

## Repository Layout

```
AIE3-1-Fusion-Model/
├── main.py                              # Model assembly entry point: assemble_model()
├── fusion/
│   ├── feature_fusion.py                # DualResNet50 backbone with CBAM, bidirectional MHA & dual FPNs
│   ├── dual_CNN.py                      # DualGeneralizedRCNN wrapper (dual RPN + dual RoI heads)
│   ├── decision_weight_regressor.py     # Random Forest training & 5-fold GroupKFold CV script
│   ├── decision_fusion.py               # Minimal loader stub for the trained weight regressor
│   └── regressor_929943.out             # Slurm evaluation log (5-fold GroupKFold MAE results)
├── util/
│   └── CBAM.py                          # ChannelAttention and SpatialAttention modules
├── data_weight.csv                      # Environmental turbidity/light -> camera_weight dataset (9,205 rows)
└── camera_weight_rf.joblib              # Pre-trained RandomForestRegressor checkpoint
```

---

## 1. Feature-Level Fusion Architecture

The feature-level detector (`main.py`, `fusion/feature_fusion.py`, `fusion/dual_CNN.py`) extends TorchVision's Faster R-CNN into a paired two-branch detector (`DualGeneralizedRCNN`) taking synchronized optical camera and sonar images as input.

### Core Components

| Component | File / Class | Details |
|---|---|---|
| Dual Backbone | `fusion/feature_fusion.py` (`DualResNet50`) | Two ResNet-50 encoders (`cam`, `sonar`) extracting multi-scale features `c2`–`c5` with channel sizes `[256, 512, 1024, 2048]`. |
| Self-Attention (CBAM) | `util/CBAM.py` (`ChannelAttention`, `SpatialAttention`) | Residual CBAM enhancement `(1 + SA * CA) * F` applied at stages `c3`, `c4`, and `c5` with independent weights per stage and modality. |
| Cross-Modal Attention & Gating | `fusion/feature_fusion.py` | Bidirectional `nn.MultiheadAttention` between flattened optical and sonar tokens at `c3` (512d, 4 heads), `c4` (1024d, 8 heads), and `c5` (2048d, 8 heads), followed by `LayerNorm` and zero-initialized learnable scalar residual gates (`c3_cam`, `c3_son`, `c4_cam`, `c4_son`, `c5_cam`, `c5_son`). |
| Dual Feature Pyramids | `fusion/feature_fusion.py` (`FPN_c`, `FPN_s`) | Separate `FeaturePyramidNetwork` heads projecting `[256, 512, 1024, 2048]` to `out_channels = 512` for each modality. |
| Dual Detection Heads | `main.py` & `fusion/dual_CNN.py` (`DualGeneralizedRCNN`) | Independent RPNs (`rpn_camera`, `rpn_sonar`; anchor sizes `32, 64, 128, 256`; aspect ratios `0.5, 1.0, 2.0`) and `MultiScaleRoIAlign` (`["c2", "c3", "c4", "c5"]`, `output_size=7`, `sampling_ratio=2`) RoI heads returning `(camera_detections, sonar_detections, losses)`. |

### Minimal Usage (Model Assembly)

```python
import torch
from torchvision.models import ResNet50_Weights
from main import assemble_model

model = assemble_model(
    class_num=4,  # background + target classes
    sonar_weight=ResNet50_Weights.DEFAULT,
    camera_weight=ResNet50_Weights.DEFAULT,
)
model.eval()

# Paired input lists of [C, H, W] float tensors in [0, 1]
cam_imgs = [torch.rand(3, 720, 1280)]
son_imgs = [torch.rand(3, 720, 1280)]

with torch.no_grad():
    cam_preds, son_preds, losses = model(cam_imgs, son_imgs)
```

During training (`model.train()`), pass both `targets_camera` and `targets_sonar` (standard TorchVision detection target dictionaries containing `boxes` and `labels`); `losses` is returned as `{"camera": {...}, "sonar": {...}}` containing both RPN and RoI head losses for each modality.

---

## 2. Decision-Level Environmental Weight Regressor

To support environment-aware decision-level fusion, `fusion/decision_weight_regressor.py` trains a `RandomForestRegressor` (`n_estimators=300`, `min_samples_leaf=50`, `random_state=10086`) to predict an optical modality reliability weight (`camera_weight`) from water turbidity and lighting level.

### Dataset (`data_weight.csv`)

| Property | Value |
|---|---|
| Total rows | `9,205` across `33` experiments (`Exp_id`) |
| Real vs. synthetic-light rows | `1,315` real (`synthetic_light == 0`), `7,890` synthetic-light |
| Input features | `ntu_avg` (`1.04`–`58.27` NTU), `light_level` (`0.25`–`1.0`) |
| Target | `camera_weight` (`0.0`–`1.8`) |

### Cross-Validation Results (`fusion/regressor_929943.out`)

Evaluated on Slurm node `ailab-l4-08` using 5-fold `GroupKFold` grouped by `Exp_id` (ensuring no experiment leaks across train/validation splits):

- **Mean MAE (all rows):** `0.1286`
- **Mean MAE (real rows only):** `0.1811`

### Loading the Pre-Trained Regressor

```python
import joblib
import pandas as pd

rf_model = joblib.load("camera_weight_rf.joblib")
sample = pd.DataFrame({"ntu_avg": [5.0, 25.0], "light_level": [1.0, 0.5]})
camera_weights = rf_model.predict(sample)
print(camera_weights)
```

*(Note: `fusion/decision_weight_regressor.py` and `fusion/decision_fusion.py` currently contain cluster-specific paths from the Slurm environment; update those paths to local relative paths when running locally.)*

---

## Dependencies

Core Python packages required by the modules in this repository:

- `torch`, `torchvision` (feature-level fusion model)
- `scikit-learn`, `pandas`, `numpy`, `joblib` (decision-level weight regressor)

---

## Code Sources & Acknowledgements

| File | Origin / Attribution |
|---|---|
| `fusion/dual_CNN.py` | Adapted from TorchVision's [`generalized_rcnn.py`](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/generalized_rcnn.py) |
| `util/CBAM.py` | Adapted from [`luuuyi/CBAM.PyTorch`](https://github.com/luuuyi/CBAM.PyTorch/blob/master/model/resnet_cbam.py) |

### Documentation & AI Disclosure

This `README.md` was drafted with AI assistance directly from the files in this repository. All other source code, model implementations, and experimental files in this repository were authored manually (aside from the third-party modules credited above) and are not AI-generated.

---

## Related Project Repositories

- **Data Collection Rig & ROS 2 Drivers:** [AIE3-1-Driver-File](https://github.com/yenkunyuan-hue/AIE3-1-Driver-File)
- **Multimodal Annotation Tool:** [AIE3-1-Annotation-Tool](https://github.com/yenkunyuan-hue/AIE3-1-Annotation-Tool)
