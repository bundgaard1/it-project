import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from src.channel import ChannelModel
from src.receiver import Receiver
from src.transmitter import Transmitter

def train_VFE(transmitter_model: Transmitter,
              receiver_model: Receiver,
              channel_model: ChannelModel,
              train_loader,
              optimizer,
              num_epochs,
              beta=0.0,
              beta_annealing=True,
              target_beta=None):

    if target_beta is None:
        target_beta = beta

    transmitter_model.train()
    receiver_model.train()

    for epoch in range(num_epochs):
        running_loss = 0.0

        # Beta annealing: start at 0, linearly increase to target_beta
        if beta_annealing:
            current_beta = target_beta * min(1.0, (epoch + 1) / 20)
        else:
            current_beta = beta

        for inputs, labels in train_loader:
            optimizer.zero_grad()

            # 1. Encode & Sample
            mu, log_var = transmitter_model(inputs)
            z = transmitter_model.reparameterize(mu, log_var)

            # 2. Add Channel Noise
            z = channel_model(z)

            # 3. Decode
            outputs = receiver_model(z)

            # 4. Calculate Losses
            class_loss = F.cross_entropy(outputs, labels)

            # Analytical KL Divergence for N(mu, sigma) || N(0, 1)
            kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            kl_loss = kl_loss / inputs.size(0) # Normalize by batch size

            total_loss = class_loss + current_beta * kl_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()

        print(f'Epoch [{epoch+1}/{num_epochs}], Beta: {current_beta:.6f}, Loss: {running_loss/len(train_loader):.4f}')
        
        #print direction of parameters

def evaluate_VFE(transmitter_model: Transmitter,
                 receiver_model: Receiver,
                 channel_model: ChannelModel,
                 test_loader):
    transmitter_model.eval()
    receiver_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            mu, log_var = transmitter_model(inputs)
            z = transmitter_model.reparameterize(mu, log_var)
            z = channel_model(z)
            outputs = receiver_model(z)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f'Accuracy on test set: {accuracy:.4f}')
    return accuracy


def get_beta_factor(epoch):
    # Linearly increase beta factor from 0 to 1 over first 20 epochs
    return min(1.0, epoch / 20)


# Inside training loop:
# current_beta = target_beta * get_beta_factor(epoch, num_epochs)
# total_loss = class_loss + current_beta * kl_loss