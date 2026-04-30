import torch
import math

class ChannelModel(torch.nn.Module):
    def __init__(self, snr_db: float):
        super(ChannelModel, self).__init__()
        self.snr_db = snr_db

    def forward(self, z):
        signal_power = z.pow(2).mean()
        noise_power = signal_power / (10 ** (self.snr_db / 10))
        noise_std = torch.sqrt(noise_power)
        noise = torch.randn_like(z) * noise_std
        return z + noise