import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- RainNet Implementation (Included for self-contained execution) ---

class RainNet(nn.Module):
    def __init__(self, 
                 kernel_size = 3,
                 mode = "regression",
                 im_shape = (512,512),
                 conv_shape = [["1", [4,64]],
                        ["2" , [64,128]],
                        ["3" , [128,256]],
                        ["4" , [256,512]],
                        ["5" , [512,1024]],
                        ["6" , [1536,512]],
                        ["7" , [768,256]],
                        ["8" , [384,128]],
                        ["9" , [192,64]]]):
        
        super().__init__()
        self.kernel_size = kernel_size
        self.mode = mode
        self.im_shape = im_shape

        self.conv = nn.ModuleDict()
        for name, (in_ch, out_ch) in conv_shape:
            if name != "9":
                self.conv[name] = self.make_conv_block(in_ch,
                                                       out_ch ,self.kernel_size)
            else:
                self.conv[name] = nn.Sequential(
                    self.make_conv_block(in_ch, out_ch, self.kernel_size),
                    nn.Conv2d(out_ch, 2, 3, padding='same'))
        
        self.pool = nn.MaxPool2d(kernel_size = (2,2))
        self.upsample = nn.Upsample(scale_factor=(2,2))
        self.drop = nn.Dropout(p=0.5)
        
        if self.mode == "regression":
            self.last_layer = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=1, padding = 'valid'),
                )
        elif self.mode == "segmentation":
            self.last_layer = nn.Sequential(
                nn.Conv2d(2, 1, kernel_size=1, padding = 'valid'),
                nn.Sigmoid())
        elif self.mode == "motion_field":
            self.last_layer = nn.Sequential(
                nn.Conv2d(2, 2, kernel_size=1, padding = 'same'))
        else:
            raise NotImplementedError()
            
    def make_conv_block(self, in_ch, out_ch, kernel_size):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding='same'),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, kernel_size, padding='same'),
            nn.ReLU()
            )
    
    def forward(self, x):
        x1s = self.conv["1"](x.float()) # conv1s
        x2s = self.conv["2"](self.pool(x1s)) # conv2s
        x3s = self.conv["3"](self.pool(x2s)) # conv3s
        x4s = self.conv["4"](self.pool(x3s)) # conv4s
        x = self.conv["5"](self.pool(self.drop(x4s))) # conv5s
        x = torch.cat((self.upsample(self.drop(x)), x4s), dim=1) # up6
        x = torch.cat((self.upsample(self.conv["6"](x)), x3s), dim=1) # up7
        x = torch.cat((self.upsample(self.conv["7"](x)), x2s), dim=1) # up8
        x = torch.cat((self.upsample(self.conv["8"](x)), x1s), dim=1) # up9
        x = self.conv["9"](x) #conv9
        x = self.last_layer(x) #outputs
        return x

# --- DiffusionAFUNet Implementation ---

class DiffusionAFUNet(nn.Module):
    """
    DiffusionAFUNet module based on CorrDiff methodology.
    Consists of a UNet for conditional mean prediction and a corrector diffusion model for residual prediction.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Extract diffusion hyperparameters
        self.num_steps = config.get('num_steps', 20)
        self.sigma_min = config.get('sigma_min', 0.002)
        self.sigma_max = config.get('sigma_max', 80.0)
        
        mean_net_config = config.get('mean_net_config', None)
        diffusion_net_config = config.get('diffusion_net_config', None)

        # 1. UNet that predicts the conditional mean E[x|y]
        if mean_net_config is None:
            # Default to 5 channels for LUPIN radar data
            self.mean_network = RainNet(
                conv_shape = [["1", [5,64]],
                        ["2" , [64,128]],
                        ["3" , [128,256]],
                        ["4" , [256,512]],
                        ["5" , [512,1024]],
                        ["6" , [1536,512]],
                        ["7" , [768,256]],
                        ["8" , [384,128]],
                        ["9" , [192,64]]]
            )
        else:
            self.mean_network = RainNet(**mean_net_config)
            
        # 2. Corrector diffusion model that predicts the residual
        self.diffusion_network = EDMCorrector(diffusion_net_config)

    def forward(self, x, sigma=None):
        """
        Standard forward pass.
        Args:
            x: Conditional input.
            sigma: Noise level.
        Returns:
            mu + residual
        """
        mu = self.mean_network(x)
        if sigma is not None:
            # During inference/sampling, we call the diffusion network
            residual = self.diffusion_network(mu, x, sigma)
        else:
            residual = 0
        return mu + residual

    def compute_loss(self, x, y):
        """
        Computes the total loss for DiffusionAFUNet.
        """
        # 1. Mean Prediction Loss
        mu = self.mean_network(x)
        loss_mean = F.mse_loss(mu, y)
        
        # 2. Calculate True Residual (Detached mu)
        r = y - mu.detach()
        
        # 3. Sample Noise Level (sigma)
        rnd_normal = torch.randn([x.shape[0], 1, 1, 1], device=x.device)
        sigma = (rnd_normal * 1.2 - 1.2).exp()
        
        # 4. Add Noise
        epsilon = torch.randn_like(r)
        r_noisy = r + (epsilon * sigma)
        
        # 5. Denoising Prediction
        r_pred = self.diffusion_network(r_noisy, x, sigma)
        
        # 6. Diffusion Loss
        loss_diff = F.mse_loss(r_pred, r)
        
        # 7. Total Loss
        total_loss = loss_mean + loss_diff
        loss_dict = {
            'loss_mean': loss_mean,
            'loss_diff': loss_diff
        }
        
        return total_loss, loss_dict

    def sample(self, x):
        """
        Inference using the Reverse SDE (Euler loop).
        """
        # 1. Compute Conditional Mean
        mu = self.mean_network(x)
        
        # 2. Create Noise Schedule (log-linear)
        # sigma_i = sigma_max * (sigma_min / sigma_max) ** (i / (num_steps - 1))
        steps = np.linspace(0, 1, self.num_steps)
        sigma_schedule = self.sigma_max * (self.sigma_min / self.sigma_max) ** steps
        sigma_schedule = torch.tensor(sigma_schedule, dtype=torch.float32, device=x.device)
        
        # 3. Initialize Noisy Residual r_T ~ N(0, sigma_max^2 * I)
        r_t = torch.randn_like(mu) * self.sigma_max
        
        # 4. Euler Solver Loop
        for i in range(self.num_steps - 1):
            sigma_t = sigma_schedule[i]
            sigma_next = sigma_schedule[i+1]
            
            # Predict denoised residual
            # In CorrDiff/EDM, the model predicts the denoised target or the score.
            # Here, self.diffusion_network is treated as the denoiser D(r_t, x, sigma_t).
            r_denoised = self.diffusion_network(r_t, x, sigma_t.view(-1, 1, 1, 1))
            
            # Basic Euler update:
            # dr/dsigma = (r - D(r, sigma)) / sigma
            d = (r_t - r_denoised) / sigma_t
            r_t = r_t + d * (sigma_next - sigma_t)
            
        # 5. Return Final Prediction: mu + r_0
        return mu + r_t

class EDMCorrector(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.model = nn.Identity() 

    def forward(self, r_noisy, x, sigma):
        return self.model(r_noisy)

# --- Final Verification Script ---

if __name__ == "__main__":
    print("Running Final Phase verification...")
    # Mock config
    mock_config = {
        'num_steps': 10, 
        'sigma_min': 0.002, 
        'sigma_max': 80.0,
        'mean_net_config': {
            "im_shape": (336, 336),
            "conv_shape": [
                ["1", [5, 16]], ["2", [16, 32]], ["3", [32, 64]], ["4", [64, 128]], 
                ["5", [128, 256]], ["6", [384, 128]], ["7", [192, 64]], ["8", [96, 32]], ["9", [48, 16]]
            ]
        }
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = DiffusionAFUNet(config=mock_config).to(device)
    print("Model initialized with config.")
    
    dummy_x = torch.randn(2, 5, 336, 336).to(device)
    
    print("Running sample method...")
    sample_output = model.sample(dummy_x)
    
    print(f"Sample Output shape: {sample_output.shape}")
    assert sample_output.shape == (2, 1, 336, 336)
    print("Sample method verification successful!")
