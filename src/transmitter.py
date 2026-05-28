import torch
import torch.nn as nn
import torch.nn.functional as F

class Transmitter(nn.Module):
    def __init__(self, hidden_dim, latent_dim):
        super(Transmitter, self).__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.fc_latent = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        x = x.view(x.size(0), -1)  # Flatten MNIST
        x = F.relu(self.fc1(x))
        z = self.fc_latent(x)
        z = torch.tanh(z)          # Enforce Peak Power Constraint: [-1, 1]
        return z