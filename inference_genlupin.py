"""
GenLUPIN: Physics-Informed Score-Based Diffusion in a Lagrangian Framework
Standardized Inference Pipeline for MWE (Minimal Working Example)

This script manages the autoregressive rollout and conditional diffusion sampling 
for the GenLUPIN architecture outside of the standard PyTorch Lightning Trainer.
It exports probabilistic ensembles into analysis-ready formats (.npy, .h5, .png).
"""

import os
import glob
import argparse
import numpy as np
import h5py
import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from omegaconf import OmegaConf

from model.GenLUPIN.GenLUPIN import GenLUPIN


# ==========================================
# TRANSFORMATION AND VISUALIZATION UTILITIES
# ==========================================
def inverse_lograinrate(log_matrix: np.ndarray) -> np.ndarray:
    """
    Converts log-rainrate back to linear scale (mm/h) using the
    dataset-specific constant (0.01) and clips to physical limits.
    """
    rainrate = np.exp(log_matrix) - 0.01
    return np.clip(np.nan_to_num(rainrate, nan=0.0), 0.0, 200.0)


def plot_dynamic_comparison(gt_rainrate, pred_rainrate, anchor_time, output_path):
    """
    Generates a comparative visualization grid dynamically based on the number
    of predicted frames, utilizing the standardized PySteps meteorological colormap.
    """
    num_pred_frames = pred_rainrate.shape[0]

    fig, axes = plt.subplots(2, num_pred_frames, figsize=(4 * num_pred_frames, 8))
    fig.suptitle(f"GenLUPIN Nowcasting - Anchor: {anchor_time}", fontsize=18, fontweight='bold')

    # --- CONFIGURING METEOROLOGICAL COLORMAP ---
    clevs = [0.1, 0.16, 0.25, 0.40, 0.63, 1.0, 1.6, 2.5, 4.0, 6.3, 10.0, 16.0, 25.0, 40.0, 63.0, 100.0, 160.0, 200.0]
    pysteps_hex_colors = [
        '#a69a9e', '#640064', '#af00af', '#dc00dc', '#3232c8', '#0064ff',
        '#0096ff', '#00c8ff', '#00ff00', '#00c800', '#ffff00', '#ffc800',
        '#ffa000', '#ff0000', '#c80000', '#820000', '#4b0000'
    ]
    cmap_custom = mcolors.ListedColormap(pysteps_hex_colors)
    cmap_custom.set_under('white')
    cmap_custom.set_bad('white')
    norm_custom = mcolors.BoundaryNorm(clevs, cmap_custom.N)

    lead_times = [f"T+{5*(i+1)} min" for i in range(num_pred_frames)]

    if num_pred_frames == 1:
        axes = np.expand_dims(axes, axis=1)

    im_pred = None
    for i in range(num_pred_frames):
        # Ground Truth Row
        ax_gt = axes[0, i]
        ax_gt.imshow(gt_rainrate[i], cmap=cmap_custom, norm=norm_custom, origin='upper', interpolation='nearest')
        ax_gt.set_title(f"Ground Truth ({lead_times[i]})", fontsize=12)
        ax_gt.axis('off')

        # Prediction Row
        ax_pred = axes[1, i]
        im_pred = ax_pred.imshow(pred_rainrate[i], cmap=cmap_custom, norm=norm_custom, origin='upper', interpolation='nearest')
        ax_pred.set_title(f"GenLUPIN ({lead_times[i]})", fontsize=12)
        ax_pred.axis('off')

    # Global Colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(im_pred, cax=cbar_ax, ticks=clevs, extend='min')
    cb.ax.set_yticklabels([str(c) for c in clevs])
    cb.set_label('Rain Rate (mm/h)', fontsize=12, labelpad=15)
    cb.ax.tick_params(labelsize=9)

    plt.subplots_adjust(wspace=0.05, hspace=0.1, right=0.9)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def pad_or_crop(tensor, target_size=336):
    """Adjusts input spatial resolution to comply with U-Net hierarchy constraints."""
    _, _, h, w = tensor.shape
    if h == target_size and w == target_size:
        return tensor
    start_h = (h - target_size) // 2
    start_w = (w - target_size) // 2
    return tensor[:, :, start_h:start_h + target_size, start_w:start_w + target_size]


# ==========================================
# CORE FORECAST LOOP 
# ==========================================
def run_forecast(model, x_input, n_leadtimes):
    """
    Executes the autoregressive prediction loop for a single ensemble member.
    Extracts the Lagrangian condition and advected baseline, then samples 
    the thermodynamic residual via EDM preconditioning.
    """
    x = x_input.clone()
    y_seq = []

    for _ in range(n_leadtimes):
        cond, mu, mf = model(x)
        mu = mu.detach()
        ct = torch.cat([cond, mu], dim=1)

        residual = model.stochastic_sampler_edm(model.advf_network, ct, mu.shape)
        y_hat = mu + residual

        y_seq.append(y_hat.squeeze(0).squeeze(0))

        # Autoregressive roll: drop oldest frame, append predicted frame
        x = torch.roll(x, -1, dims=1)
        x[:, -1] = y_hat.squeeze()

    return torch.stack(y_seq, dim=0)


# ==========================================
# MAIN INFERENCE ENGINE
# ==========================================
def run_inference(checkpoint_path, config_path, data_dir, output_dir, cli_ensembles=None):
    print("🚀 [INIT] Initializing GenLUPIN Architecture...")

    npy_dir = os.path.join(output_dir, "npy_data")
    h5_dir = os.path.join(output_dir, "h5_data")
    png_dir = os.path.join(output_dir, "visualizations")
    
    for directory in [npy_dir, h5_dir, png_dir]:
        os.makedirs(directory, exist_ok=True)

    cfg = OmegaConf.load(config_path)

    # Prioritize CLI argument over YAML defaults
    num_ensembles = cli_ensembles if cli_ensembles is not None else cfg.prediction.num_ensembles
    n_leadtimes = cfg.prediction.predict_leadtimes
    print(f"⚙️  [CONFIG] Executing with {num_ensembles} ensembles per sample, {n_leadtimes} lead times.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"📦 [LOAD] Restoring checkpoint from: {os.path.basename(checkpoint_path)}")
    model = GenLUPIN.load_from_checkpoint(checkpoint_path, config=cfg, map_location=device, weights_only=False)
    model.to(device)
    model.eval()
    torch.set_grad_enabled(False)

    sample_files = sorted(glob.glob(os.path.join(data_dir, '*.h5')))
    print(f"📂 [READY] Found {len(sample_files)} evaluation samples.\n")

    for file_path in sample_files:
        with h5py.File(file_path, 'r') as f:
            inputs_np = f['inputs'][:]
            targets_np = f['targets'][:]
            anchor = f.attrs['anchor_time']

        print(f"⚡ [INFERENCE] Processing event at: {anchor}")
        safe_name = anchor.replace(" ", "_").replace(":", "")

        x_tensor = torch.tensor(inputs_np, dtype=torch.float32).unsqueeze(0)
        x_tensor = pad_or_crop(x_tensor, target_size=336).to(device)
        
        # Ensure the model receives exactly 5 historical frames prior to inference mapping
        x_tensor_sliced = x_tensor[:, -5:, :, :]

        ensemble_preds = []
        for e in range(num_ensembles):
            pred = run_forecast(model, x_tensor_sliced, n_leadtimes=n_leadtimes)
            ensemble_preds.append(pred.cpu().numpy())
            print(f"   -> Ensemble member [{e + 1}/{num_ensembles}] generated.")

        ensemble_array = np.stack(ensemble_preds, axis=0) 

        # Spatially align ground truth to match the prediction dimensions
        if targets_np.shape[1] != 336:
            start_h = (targets_np.shape[1] - 336) // 2
            start_w = (targets_np.shape[2] - 336) // 2
            targets_np = targets_np[:, start_h:start_h + 336, start_w:start_w + 336]

        num_pred_frames = ensemble_array.shape[1]
        targets_np_sliced = targets_np[:num_pred_frames, :, :]

        # --- EXPORT DATA ARCHIVES ---
        npy_path = os.path.join(npy_dir, f"pred_{safe_name}.npy")
        np.save(npy_path, {'prediction': ensemble_array, 'ground_truth': targets_np_sliced})

        h5_path = os.path.join(h5_dir, f"pred_{safe_name}.h5")
        with h5py.File(h5_path, 'w') as hf_out:
            hf_out.create_dataset('prediction', data=ensemble_array, compression="gzip")
            hf_out.create_dataset('ground_truth', data=targets_np_sliced, compression="gzip")
            hf_out.attrs['anchor_time'] = anchor

        # --- GENERATE QUALITATIVE VISUALIZATION ---
        gt_linear = inverse_lograinrate(targets_np_sliced)
        pred_linear_member0 = inverse_lograinrate(ensemble_array[0])

        png_path = os.path.join(png_dir, f"vis_{safe_name}.png")
        plot_dynamic_comparison(gt_linear, pred_linear_member0, anchor, png_path)

        print("   ✅ Data completely exported (.npy, .h5, .png).\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GenLUPIN Inference Script")
    parser.add_argument("--ens", type=int, default=None, help="Override number of ensembles (e.g., --ens 1)")
    args = parser.parse_args()

    # Standardized paths for repository structure
    CHECKPOINT = "model_ckpt/genlupin.ckpt"
    CONFIG = "config/inference_config.yaml"
    DATA_DIR = "dataset_samples"
    OUTPUT_DIR = "outputs/GenLUPIN_Results"

    run_inference(CHECKPOINT, CONFIG, DATA_DIR, OUTPUT_DIR, cli_ensembles=args.ens)