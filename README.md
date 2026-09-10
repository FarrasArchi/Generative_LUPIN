# GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3730270-00629B.svg)](https://doi.org/10.1109/ACCESS.2026.3730270)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Data License: CC BY-NC-ND 4.0](https://img.shields.io/badge/Data_License-CC_BY--NC--ND_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Official PyTorch implementation of the research paper:  
**"GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework for Spectrally Consistent Precipitation Nowcasting"** (*IEEE Access*, Vol. 14, 2026).

GenLUPIN is a generative deep learning framework designed to resolve the generative trilemma in meso-$\gamma$ scale precipitation nowcasting. By conditionally guiding a Probability Flow Ordinary Differential Equation (PF-ODE) diffusion process within a frozen Lagrangian advection manifold, GenLUPIN suppresses unphysical hallucinations, preserves spectral power across the Kolmogorov energy cascade, and prevents advective phase drift.

---

## 1. Getting Started

Clone this repository to your local machine or compute cluster:

```bash
git clone https://github.com/FarrasArchi/Generative_LUPIN.git
cd Generative_LUPIN
```

---

## 2. Installation & Environment Setup

To ensure seamless compilation of C-extensions (specifically `pysteps` under CUDA-enabled environments), execute the installation in two steps:

```bash
# 1. Install Cython and NumPy first to prepare the C-extension build toolchain
pip install cython numpy

# 2. Install dependencies without build isolation
pip install -r requirements.txt --no-build-isolation
```

> **Note:** `requirements.txt` employs relaxed version pinning (`>=`) to avoid overriding pre-configured system-level PyTorch/CUDA installations.

---

## 3. Repository Structure

```text
Generative_LUPIN/
│
├── config/                             # Experiment and model configurations
│   └── inference_config.yaml           # Sampling and diffusion hyperparameters
│
├── demo_raw/                           # Minimal Working Example (MWE) raw radar files
│   └── 2018090217*.h5                  # 11 unmodified radar scans for 1 demo event
│
├── edm/                                # Elucidated Diffusion Models (EDM) engine
│   ├── dnnlib/                         # Core network abstraction layers
│   ├── torch_utils/                    # PyTorch acceleration utilities
│   ├── training/                       # Network architectures
│   └── edm_conditional.py              # Conditional Lagrangian diffusion sampler
│
├── evaluation_jupyter_notebooks/       # Verification and visualization suites
│   ├── evaluation_results_all_models/  # Benchmark JSON evaluation logs
│   ├── prediction_results_all_models/  # Lightweight comparison grids
│   ├── evaluation_all_models.ipynb     # Comparative paper figure reproduction
│   └── evaluation_genlupin_model.ipynb # Independent GenLUPIN verification
│
├── model/                              # Model architecture definitions
│   └── GenLUPIN/
│       └── GenLUPIN.py                 # LightningModule mapping Lagrangian diffusion
│
├── model_ckpt/                         # Model checkpoint directory
│   └── genlupin.ckpt                   # Pre-trained checkpoint weights
│
├── modelcomponents/                    # Shared network building blocks
│   └── RainNet/                        # Baseline feature extraction blocks
│
├── generate_samples.py                 # Physics-informed sample generator
├── inference_genlupin.py               # Main probabilistic inference pipeline
├── README.md                           # Documentation
└── requirements.txt                    # Python environment dependencies
```

---

## 4. Quickstart Demo (Minimal Working Example)

To facilitate immediate reproduction of results without downloading multi-gigabyte archives, this repository includes an unmodified raw sequence for one convective event (`2018-09-02 17:25:00`) in `demo_raw/`.

### Step 1: Generate Evaluation Sample

Convert the raw radar reflectivity volumes into standardized physical tensors:

```bash
python generate_samples.py
```

By default, the script reads from `demo_raw/` and compiles `sample_20180902_172500.h5` into `dataset_samples/`.

#### Evaluation Data Structure
Each generated `.h5` file represents a self-contained evaluation container:
* **`inputs`**: Array of shape `(5, 340, 340)` covering historical radar observations from $T-20$ to $T_0\text{ min}$.
* **`targets`**: Array of shape `(6, 340, 340)` covering future lead times from $T+5$ to $T+30\text{ min}$, serving directly as the meteorological **Ground Truth**.
* **Physics Pipeline**: $\text{uint8} \rightarrow \text{dBZ} \rightarrow \text{Rain Rate } (\text{mm/h}) \rightarrow \log(R + 0.01)$ with a float16 bottleneck to guarantee numerical identity with benchmark evaluations.

### Step 2: Run Probabilistic Inference

Execute the pre-trained diffusion model:

```bash
# Fast verification: 1 ensemble member
python inference_genlupin.py --ens 1

# Full probabilistic run: 30 ensemble members
python inference_genlupin.py --ens 30
```

**Exported Outputs (`outputs/GenLUPIN_Results/`):**
1. **`.npy`**: NumPy structured arrays containing ensemble prediction tensors and ground-truth matrices.
2. **`.h5`**: Compressed meteorological HDF5 archives suitable for long-term storage and downstream analysis.
3. **`.png`**: Visual verification plots rendered with the PySteps logarithmic colormap.

---

## 5. Full Benchmark Reproduction

To reproduce the complete quantitative benchmark across all 18 convective events reported in the paper:

1. **Download Raw Radar Archive:**  
   Obtain the dataset directly from Mendeley Data:  
   > Pavlík, Peter (2020), "Maly Javornik Radar", Mendeley Data, V1, doi: [10.17632/whwgrycztz.1](https://doi.org/10.17632/whwgrycztz.1).

2. **Compile Evaluation Sequences:**  
   Point the generator to your extracted archive directory:
   ```bash
   python generate_samples.py --raw-dir /path/to/extracted/raw --out-dir dataset_samples
   ```

3. **Autonomous Convective Discovery (Optional):**  
   To discover valid 11-frame zero-gap convective sequences across arbitrary radar observation archives:
   ```bash
   python generate_samples.py --raw-dir /path/to/extracted/raw --auto-discover --min-rain 10.0
   ```

---

## 6. Evaluation & Paper Figures

* **Independent Skill Verification:**  
  Execute `evaluation_jupyter_notebooks/evaluation_genlupin_model.ipynb` to evaluate FSS, CRPS, RAPSD, and SAL against ground truth observations.
* **Comparative Multi-Model Benchmarking:**  
  Execute `evaluation_jupyter_notebooks/evaluation_all_models.ipynb` to reproduce the comparative figures against LINDA, LUPIN, STEPS, and DiffCast.

---

## 7. License & Data Notice

* **Codebase:** The GenLUPIN model architecture, generator, and inference routines are licensed under the **[MIT License](LICENSE)**.
* **Radar Data Excerpts:** Unmodified raw radar files located in `demo_raw/` are provided strictly for academic verification under the original **[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/)** license (© Slovak Hydrometeorological Institute / Peter Pavlík).

---

## Acknowledgments

This research builds upon and adapts several open-source implementations:
* **RainNet** architecture (`modelcomponents/RainNet/`): Ayzel et al. ([HydroGo/rainnet](https://github.com/hydrogo/rainnet)).
* **EDM (Elucidated Diffusion Models)** (`edm/`): Karras et al., NVIDIA Research ([NVlabs/edm](https://github.com/NVlabs/edm), licensed under CC BY-NC-SA 4.0).
* **LUPIN**: Kempelen Institute of Intelligent Technologies ([kinit-sk/LUPIN](https://github.com/kinit-sk/LUPIN)), based on Lagrangian CNN principles by Ritvanen et al. (FMI).

---

## Citation

If you find this codebase or methodology useful in your research, please cite our article:

```bibtex
@article{maggaukang2026genlupin,
  author  = {Maggaukang, Muhammad Farras Archi and Arifin, Ajib Setyo and Gunawan, Dadang},
  journal = {IEEE Access},
  title   = {GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework for Spectrally Consistent Precipitation Nowcasting},
  year    = {2026},
  volume  = {14},
  pages   = {136071--136088},
  doi     = {10.1109/ACCESS.2026.3730270}
}
```