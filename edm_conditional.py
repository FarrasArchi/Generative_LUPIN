import sys
import os
import torch
import numpy as np

# --- FOOLPROOF PATH INJECTION ---
# Memaksa Python melihat ke dalam folder edm di LUPIN_Duplication
EDM_PATH = "/content/GenLUPIN_Duplication/edm"
if EDM_PATH not in sys.path:
    sys.path.insert(0, EDM_PATH)  # insert(0) memaksa path ini jadi prioritas utama!

# Sekarang baru import modul NVIDIA-nya
from torch_utils import persistence
from training import networks

@persistence.persistent_class
class EDMPrecondConditional(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution.
        img_channels,                       # Number of color channels (target).
        cond_channels   = 0,                # Number of conditional channels.
        label_dim       = 0,                # Number of class labels, 0 = unconditional.
        use_fp16        = False,            # Execute the underlying model at FP16 precision?
        sigma_min       = 0,                # Minimum supported noise level.
        sigma_max       = float('inf'),     # Maximum supported noise level.
        sigma_data      = 0.5,              # Expected standard deviation of the training data.
        model_type      = 'DhariwalUNet',   # Class name of the underlying model.
        **model_kwargs,                     # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.cond_channels = cond_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data

        model_fn = getattr(networks, model_type)
        self.model = model_fn(
            img_resolution=img_resolution,
            in_channels=img_channels + cond_channels,
            out_channels=img_channels,
            label_dim=label_dim,
            **model_kwargs
        )

    def forward(self, x, sigma, cond=None, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)

        if self.cond_channels > 0:
            if cond is None:
                raise ValueError(f"Model expects {self.cond_channels} conditional channels, but got None.")
            cond = cond.to(torch.float32)

        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        x_in = c_in * x

        if self.cond_channels > 0:
            model_input = torch.cat([x_in, cond], dim=1)
        else:
            model_input = x_in

        F_x = self.model(model_input.to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)
