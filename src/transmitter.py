class Transmitter(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(Transmitter, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.tanh(x)  # Power constraint
        return x