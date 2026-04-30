import torch
import torch.nn as nn


class Receiver(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Receiver, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.ReLU()

    @staticmethod
    def reparameterize(mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, z_or_mu, log_var=None):
        # If log_var is provided, treat z_or_mu as mu from the transmitter
        if log_var is not None:
            x = self.reparameterize(z_or_mu, log_var)
        else:
            x = z_or_mu

        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        x = self.activation(self.fc1(x))
        x = self.fc2(x)
        return x