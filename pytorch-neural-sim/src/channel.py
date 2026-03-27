class ChannelModel(torch.nn.Module):
    def __init__(self, noise_variance):
        super(ChannelModel, self).__init__()
        self.noise_variance = noise_variance

    def forward(self, z):
        noise = torch.randn_like(z) * torch.sqrt(self.noise_variance)
        return z + noise