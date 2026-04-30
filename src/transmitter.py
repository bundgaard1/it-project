import torch.nn as nn
import torch.nn.functional as F
import torch

class Transmitter(nn.Module):
    def __init__(self, hidden_dim, latent_dim):
        super(Transmitter, self).__init__()

        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_std = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        x = x.view(x.size(0), -1) # Flatten MNIST
        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        mu = torch.tanh(mu)  # Power constraint: constrain to [-1, 1]
        log_var = self.fc_std(x) # We use log_var for numerical stability
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std