import torch
import math

class ChannelModel(torch.nn.Module):
    def __init__(self, snr_db: float):
        super(ChannelModel, self).__init__()
        self.snr_db = snr_db
        # Peak power P = 1 due to Tanh constraint. Calculate fixed variance.
        self.sigma_sq = 1.0 / (10 ** (self.snr_db / 10))
        self.sigma = math.sqrt(self.sigma_sq)

    def forward(self, z):
        # Channel noise injection using fixed environmental stddev
        noise = torch.randn_like(z) * self.sigma
        return z + noise
    
    def noise_var(self):
        """Returns the fixed channel noise variance (sigma^2) for VIB math."""
        return self.sigma_sq