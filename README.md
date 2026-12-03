# LSAL-Net (Local Spectral Adaptive Learning Network)

PyTorch implementation of *LSAL-Net: Local Spectral Adaptive Learning Network for Land Cover Change Detection With Hyperspectral Remote Sensing Images*.

## Introduction

LSAL-Net detects land-cover changes from two hyperspectral images of the same scene acquired at different times. Local Adaptive Spectral Weight Learning (LASWL) identifies informative bands within each superpixel. Differential Feature Interactive Fusion (DFIF) combines features from the two dates, and Spectral Alignment Cross-Attention (SACA) aligns the original and spectrally enhanced features.

![Overview of the LSAL-Net architecture](assets/lsal-net-architecture.png)

## Requirements

- Python 3.9
- PyTorch and a compatible TorchVision release

```bash
python -m pip install torch torchvision
python -m pip install "numpy<2" scipy scikit-learn scikit-image opencv-python matplotlib h5py networkx einops thop
```

## Data Preparation

The default run in `main.py` uses the USA dataset (`dataset_src = 2`), CPU execution and 2,000 initial SLIC segments. The input files are supplied separately. Place the files at the locations below or update the paths in `data_process.py` and `main.py`.

| File | Default directory | MATLAB variable |
| --- | --- | --- |
| `Sa1.mat` | `D:/RS_dataset/USA/` | `T1` |
| `Sa2.mat` | `D:/RS_dataset/USA/` | `T2` |
| `SaGT.mat` | `D:/RS_dataset/USA/` | `GT` |
| `usa1.mat` | `D:/11.1/weight/` | `img` |
| `usa2.mat` | `D:/11.1/weight/` | `img` |

The two `img` arrays hold precomputed spectral weights and must match the scene in height, width and band count. The main script reads both arrays at the default `alpha = 1`, which retains all bands.

`data_process.py` also defines loaders for China (`1`), River (`3`), Hermiston (`4`), Bay Area (`5`) and Santa Barbara (`6`). For another scene, set `dataset_src` in `main.py` and update the spectral-weight and output paths for that scene. Bay Area and Santa Barbara also require filtering background label `2` from the binary classifier's training samples.

## Running LSAL-Net

The source archive requires a `configs.py` file next to `main.py`. Add this minimal configuration for the three dataset splits.

```python
data = {
    "trl_data": {"phase": "trl"},
    "tru_data": {"phase": "tru"},
    "test_data": {"phase": "test"},
}
```

After preparing the inputs and configuration, run the following commands from the repository root in PowerShell. Adjust the directory command if you changed the output paths in `main.py`.

```powershell
New-Item -ItemType Directory -Force -Path "D:\11.1\img_oa_new" | Out-Null
python main.py
```

The default run writes `usa_alpha_1.bmp` and `usa_alpha1.txt` to `D:/11.1/img_oa_new/`. The text report contains the confusion matrix, OA, kappa, precision, recall and F1 calculated on the assembled change map. Complexity reports are saved under `parameter/`.

