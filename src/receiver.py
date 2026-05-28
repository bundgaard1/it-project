import torch
import torch.nn as nn

class Receiver(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Receiver, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.ReLU()

    def forward(self, z_hat):
        if z_hat.dim() > 2:
            z_hat = z_hat.view(z_hat.size(0), -1)
        x = self.activation(self.fc1(z_hat))
        x = self.fc2(x)
        return x