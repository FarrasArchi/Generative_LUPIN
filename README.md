# GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official PyTorch implementation of the paper: **"GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework for Spectrally Consistent Precipitation Nowcasting"**.

GenLUPIN is a generative deep learning framework designed to resolve the generative trilemma in meso-$\gamma$ scale precipitation nowcasting. By conditionally guiding a Probability Flow Ordinary Differential Equation (PF-ODE) diffusion process with a deterministic Lagrangian advection manifold, GenLUPIN effectively mitigates numerical dissipation, preserves morphological realism, and prevents spatial phase drift.

---

## 1. Getting Started

Clone this repository to your local machine or cloud environment (e.g., Google Colab, AWS, or local server):

```bash
git clone [https://github.com/FarrasArchi/Generative_LUPIN.git](https://github.com/FarrasArchi/Generative_LUPIN.git)
cd Generative_LUPIN
```

## 2. Repository Structure

The repository is organized to facilitate easy replication and minimal working example (MWE) testing:

```text
Generative_LUPIN/
│
├── config/                             # Configuration files
│   └── inference_config.yaml           # Hyperparameters for diffusion and network
│
├── dataset_samples/                    # Minimal Working Example (MWE) dataset
│   └── *.h5                            # 18 extreme convective storm events (Malý Javorník)
│
├── edm/                                # Elucidated Diffusion Models (EDM) core modules
│
├── evaluation_jupyter_notebooks/       # Evaluation and visualization scripts
│   ├── evaluation_results_all_models/  # Pre-computed evaluation metrics (.json) for all models
│   ├── prediction_results_all_models/  # Lightweight (sliced) HDF5 samples for GitHub visual grids
│   ├── evaluation_genlupin_model.ipynb # Notebook for evaluating GenLUPIN metrics independently
│   └── evaluation_all_models.ipynb     # Notebook for generating comparative paper figures & spatial plotting
│
├── model/                              # Model architecture definitions
│   └── GenLUPIN/
│       └── GenLUPIN.py                 # Core LightningModule mapping the Lagrangian diffusion
│
├── modelcomponents/                    # Reusable neural network blocks (RainNet, U-Net)
│
├── model_ckpt/                         # Directory for pre-trained weights
│   ├── genlupin.ckpt                   # GenLUPIN generative model checkpoint 
│   └── mfunet.ckpt                     # Pre-trained Motion Field U-Net checkpoint
│
├── outputs/                            # Target directory for local predictions and generated metrics
│
├── inference_genlupin.py               # Main CLI script for generating probabilistic ensembles
└── requirements.txt                    # Python environment dependencies
```

## 3. Installation & Setup

To ensure compatibility, especially when running in environments with pre-compiled CUDA drivers (like Google Colab), it is **highly recommended** to bypass build isolation for the `pysteps` dependency. 

Execute the following commands in your terminal:

```bash
# 1. Install Cython and Numpy first to prepare the C-extension build environment
pip install cython numpy

# 2. Install the remaining requirements without build isolation
pip install -r requirements.txt --no-build-isolation
```
*Note: The `requirements.txt` utilizes relaxed version pinning (`>=`) to prevent overriding your system's native GPU-accelerated PyTorch installation.*

## 4. Running Inference (Minimal Working Example)

We provide a standardized MWE dataset containing 18 extreme convective sequences. You can generate stochastic predictions using the `inference_genlupin.py` script. 

To run a quick test with a single ensemble member:
```bash
python inference_genlupin.py --ens 1
```

To run a full probabilistic generation (e.g., 30 ensemble members):
```bash
python inference_genlupin.py --ens 30
```

**Output Formats:**
Upon successful execution, the model will populate the `outputs/GenLUPIN_Results/` directory with three types of data:
1. **`.npy` files:** Raw NumPy dictionaries containing the stacked prediction matrices and the ground truth.
2. **`.h5` files:** HDF5 archives (compressed) suitable for standardized meteorological archiving.
3. **`.png` files:** Qualitative side-by-side visualizations utilizing the operational PySteps logarithmic colormap.

## 5. Evaluating GenLUPIN

To evaluate the predictive skill of the generated GenLUPIN ensembles against the ground truth, open and execute the following Jupyter Notebook:

```bash
evaluation_jupyter_notebooks/evaluation_genlupin_model.ipynb
```
This notebook automatically reads the generated `.npy` files and computes standard meteorological verification metrics (e.g., FSS, CRPS, RAPSD, SAL).

## 6. Comparative Evaluation & Visualization (Paper Figures)

To reproduce the exact quantitative plots and qualitative spatial visual grids presented in the manuscript (comparing GenLUPIN against LINDA, LUPIN, STEPS, and DiffCast), utilize the comprehensive visualization notebook:

```bash
evaluation_jupyter_notebooks/evaluation_all_models.ipynb
```
This notebook serves two primary purposes for the manuscript:

1. Quantitative Plots: Parses the pre-computed JSON evaluation logs located in evaluation_results_all_models/ to render publication-ready, high-resolution figures.

2. Spatial Visual Grids: Utilizes the lightweight, sliced HDF5 samples located in prediction_results_all_models/ to dynamically generate comparative meteorological grids with inset zooms, allowing reviewers to verify the spatial fidelity without requiring the massive full-scale datasets.

---

## Citation
If you find this code or dataset useful for your research, please cite our paper:
*(Citation details will be updated upon acceptance in IEEE Access)*