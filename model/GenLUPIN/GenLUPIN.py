"""GenLUPIN Model Architecture"""

import math
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import pytorch_lightning as pl

from modelcomponents import RainNet as RN

try: 
    from edm.edm_conditional import EDMPrecondConditional
except ImportError: 
    sys.path.append('.')
    from GenLUPIN_Duplication.edm.edm_conditional import EDMPrecondConditional

class GenLUPIN(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.input_shape = config.model.mfunet.input_shape
        self.personal_device = torch.device(config.train_params.device)

        # --- FORCE MFUNET ARCHITECTURE (MATCHING CHECKPOINT) ---
        # The checkpoint expects: 6 input channels, starting with 8 filters
        forced_conv_shape = [
            ["1", [6, 8]],   
            ["2", [8, 16]],
            ["3", [16, 32]],
            ["4", [32, 64]],
            ["5", [64, 128]],
            ["6", [192, 64]], 
            ["7", [96, 32]],  
            ["8", [48, 16]],  
            ["9", [24, 8]]    
        ]
        self.mfunet_network = RN(
            kernel_size=3, 
            mode="motion_field", 
            im_shape=[336, 336], 
            conv_shape=forced_conv_shape
        )

        # --- DIFFUSION PARAMETERS ---
        self.sigma_min = getattr(config.model, 'sigma_min', 0.002)
        self.sigma_max = getattr(config.model, 'sigma_max', 80.0)
        self.sigma_data = getattr(config.model, 'sigma_data', 0.5)
        self.rho = getattr(config.model, 'rho', 7)
        self.P_mean = getattr(config.model, 'P_mean', -1.2)
        self.P_std = getattr(config.model, 'P_std', 1.2)
        self.num_steps = getattr(config.model, 'num_steps', 18)
        self.S_churn = getattr(config.model, 'S_churn', 0)
        self.S_min = getattr(config.model, 'S_min', 0)
        self.S_max = getattr(config.model, 'S_max', float('inf'))
        self.S_noise = getattr(config.model, 'S_noise', 1)
        self.num_ensembles = getattr(config.prediction, 'num_ensembles', 1)

        # --- ADVF NETWORK (DIFFUSION SAMPLER) ---
        self.advf_network = EDMPrecondConditional(
            img_resolution=config.model.advfunet.input_shape[1], 
            img_channels=1, 
            cond_channels=config.model.advfunet.input_shape[0] + 1,
            model_type=getattr(config.model, 'diffusion_network', 'SongUNet'), 
            sigma_min=self.sigma_min, 
            sigma_max=self.sigma_max, 
            sigma_data=self.sigma_data,
            embedding_type='positional', 
            encoder_type='standard', 
            decoder_type='standard', 
            channel_mult_noise=1, 
            resample_filter=[1, 1],
            model_channels=32, 
            channel_mult=[1, 2, 2, 2], 
            dropout=0.13, 
            use_fp16=True
        )

        # --- OPTIMIZATION & LOSS PARAMETERS ---
        if config.model.loss.name == "rmse": 
            self.criterion = RMSELoss()
        else: 
            self.criterion = nn.MSELoss()
            
        self.train_leadtimes = config.model.train_leadtimes
        self.verif_leadtimes = config.train_params.verif_leadtimes
        self.predict_leadtimes = config.prediction.predict_leadtimes
        self.apply_differencing = config.model.apply_differencing
        
        self.train_loss_weights = np.ones(self.train_leadtimes) / self.train_leadtimes
        self.verif_loss_weights = np.ones(self.verif_leadtimes) / self.verif_leadtimes
        self.lr = float(config.model.lr)
        self.lr_sch_params = config.train_params.lr_scheduler
        self.automatic_optimization = False

    def forward(self, x):
        # --- INPUT ADAPTER ---
        # MFUNet expects 6 channels. Pad the last channel if the dataset provides 5.
        if x.shape[1] == 5:
            x_in = torch.cat([x, x[:, -1:]], dim=1) 
        else:
            x_in = x

        # --- DIRECT MFUNET INGESTION ---
        # Data is already in Log-Rainrate format; no further log transformations required.
        mf = self.mfunet_network(x_in)
        
        extrapolated = self._extrapolate(1, x[:, -1:], TF.gaussian_blur(mf, 255, 127))
        x_lagrangian = x.clone()
        
        for i in range(x.shape[1]): 
            x_lagrangian[:, i] = self._extrapolate(x_lagrangian.shape[1] - i, x_lagrangian[:, [i]], mf)[:, -1]
            
        if self.apply_differencing: 
            return torch.diff(x_lagrangian, dim=1), extrapolated, mf
            
        return x_lagrangian, extrapolated, mf

    def configure_optimizers(self): 
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def training_step(self, batch, batch_idx):
        opt = self.optimizers()
        opt.zero_grad()
        loss = self._iterative_prediction(batch, "train")["total_loss"]
        self.manual_backward(loss)
        opt.step()
        self.log("train_loss", loss, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        with torch.no_grad(): 
            res = self._iterative_prediction(batch, "valid")
        self.log("val_loss", res["total_loss"])
        return {"prediction": res["prediction"], "loss": res["total_loss"]}

    def test_step(self, batch, batch_idx):
        with torch.no_grad(): 
            res = self._iterative_prediction(batch, "test")
        self.log("test_loss", res["total_loss"])
        return {"prediction": res["prediction"], "loss": res["total_loss"]}

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # --- ENSEMBLE GENERATION ---
        num_ensembles = self.num_ensembles
        ensemble_list = []

        with torch.no_grad(): 
            for _ in range(num_ensembles):
                # The 'stochastic_sampler_edm' introduces stochasticity, 
                # generating variations in the convective patterns per loop.
                res = self._iterative_prediction(batch, "test")
                ensemble_list.append(res["prediction"])
        
        # Aggregate all ensemble members into a single tensor
        # Stacked along dimension 2 to match shape: [Batch, Leadtime, Ensemble, H, W]
        stacked_ensembles = torch.stack(ensemble_list, dim=2)
        return stacked_ensembles

    def stochastic_sampler_edm(self, net, cond, shape):
        dev = cond.device
        x = torch.randn(shape, device=dev) * self.sigma_max
        
        steps = (self.sigma_max**(1/self.rho) + torch.arange(18, dtype=torch.float64, device=dev)/(17)*(self.sigma_min**(1/self.rho)-self.sigma_max**(1/self.rho)))**self.rho
        steps = torch.cat([steps, torch.zeros_like(steps[:1])])
        
        for i, (tc, tn) in enumerate(zip(steps[:-1], steps[1:])):
            gamma = min(self.S_churn/18, np.sqrt(2)-1) if self.S_min <= tc <= self.S_max else 0
            th = tc + gamma * tc
            x_hat = x + (th**2 - tc**2).sqrt() * self.S_noise * torch.randn_like(x)
            
            d = (x_hat - net(x_hat, th, cond=cond)) / th
            x = x_hat + (tn - th) * d
            
            if i < 17: 
                d_p = (x - net(x, tn, cond=cond)) / tn
                x = x_hat + (tn - th) * 0.5 * (d + d_p)
                
        return x

    def _extrapolate(self, steps, p, mf):
        v = mf / (mf.shape[-1] / 2)
        xv, yv = torch.meshgrid(torch.arange(v.shape[-2]), torch.arange(v.shape[-1]))
        xy = torch.stack([yv, xv]).to(p.device)
        xy = (xy / (v.shape[-1] / 2) - 1)
        
        out = torch.zeros((p.shape[0], steps, p.shape[2], p.shape[3]), device=p.device)
        disp = torch.zeros((v.shape[0], 2, v.shape[2], v.shape[3]), device=p.device)
        
        for t in range(steps):
            disp -= F.grid_sample(v, (xy.unsqueeze(0) + disp).movedim(1, -1), 'bilinear', 'border', True)
            out[:, t:t+1] = F.grid_sample(p, (xy.unsqueeze(0) + disp).movedim(1, -1), 'bilinear', 'zeros', True)
            
        return out

    def _iterative_prediction(self, batch, stage):
        x, y, _ = batch
        x = x.squeeze(2).float()
        y = y.squeeze(2).float()
        
        n_lead = self.train_leadtimes if stage == "train" else self.verif_leadtimes
        y_seq = torch.empty((x.shape[0], n_lead, *self.input_shape[1:]), device=self.personal_device)
        total_loss = 0
        
        for i in range(n_lead):
            cond, mu, mf = self(x)
            mu = mu.detach()
            ct = torch.cat([cond, mu], dim=1)
            yt = y[:, None, i, :, :].clone()
            res = yt - mu
            
            if stage == "train":
                sig = (torch.randn([res.shape[0], 1, 1, 1], device=res.device) * self.P_std + self.P_mean).exp()
                n_res = res + torch.randn_like(res) * sig
                den = self.advf_network(n_res, sig, cond=ct)
                loss = ((sig**2 + self.sigma_data**2) / (sig * self.sigma_data)**2 * (den - res)**2).mean()
                total_loss += loss
                y_hat = yt
            else:
                y_hat = mu + self.stochastic_sampler_edm(self.advf_network, ct, mu.shape)
                total_loss += self.criterion(y_hat, yt)
                
            y_seq[:, i] = y_hat.squeeze()
            x = torch.roll(x, -1, dims=1)
            x[:, -1] = y_hat.squeeze()
            
        return {"total_loss": total_loss, "prediction": y_seq}

class RMSELoss(nn.Module):
    def __init__(self, eps=1e-6): 
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps
        
    def forward(self, yhat, y): 
        return torch.sqrt(self.mse(yhat, y) + self.eps)