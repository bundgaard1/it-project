

import torch
import torch.nn.functional as F
from typing import Optional
from src.channel import ChannelModel
from src.receiver import Receiver
from src.transmitter import Transmitter

class TrainMetrics:
    def __init__(self):
        self.epoch = []
        self.ce_loss = []
        self.kl_loss = []
        self.beta = []
        self.train_acc = []
    
    def add_epoch(self, epoch, ce_loss, kl_loss, beta, train_acc):
        self.epoch.append(epoch)
        self.ce_loss.append(ce_loss)
        self.kl_loss.append(kl_loss)
        self.beta.append(beta)
        self.train_acc.append(train_acc)

def KL_divergence(z, sigma_sq):
    # KL divergence between q(z|x) and p(z) where p(z) is standard normal
    # q(z|x) is implicitly defined by the noise added in the channel
    # Approximate KL divergence using the provided formula from the paper (equation 6)
    k1, k2, k3 = 0.63576, 1.87320, 1.48695
    alpha = sigma_sq / (z.pow(2) + 1e-7)
    log_alpha = torch.log(alpha + 1e-7)
    approx_minus_kl = k1 * torch.sigmoid(k2 + k3 * log_alpha) - 0.5 * torch.log(1 + 1.0 / alpha) - k1
    # paper says that C=-k1 is a good choice to ensure KL is non-negative, but we can just take the mean of the per-sample KL losses
    kl_loss_per_sample = -torch.sum(approx_minus_kl, dim=1)
    kl_div = torch.mean(kl_loss_per_sample)
    return kl_div


def train_VFE(transmitter_model: Transmitter,
              receiver_model: Receiver,
              channel_model: ChannelModel,
              train_loader,
              optimizer,
              num_epochs,
              beta,
              beta_annealing = 0) -> TrainMetrics:
    
    transmitter_model.train()
    receiver_model.train()

    metrics = TrainMetrics()

    # Constants provided in paper equation (6)
  
    sigma_sq = channel_model.noise_var()

    for epoch in range(num_epochs):
        ce_running_loss = 0.0
        kl_running_loss = 0.0
        running_accuracy = 0.0
        if beta_annealing != 0:
            # Linear scheduler over first 10 epochs
            current_beta = beta * min(1.0, (epoch + 1) / beta_annealing)
        else:
            current_beta = beta

        for inputs, labels in train_loader:
            optimizer.zero_grad()

            # 1. Deterministic Encode
            z = transmitter_model(inputs)

            # 2. Add Wireless Channel Noise
            z_hat = channel_model(z)

            # 3. Server Inference Decode
            outputs = receiver_model(z_hat)

            # 4. Calculate Task Distortion Loss
            class_loss = F.cross_entropy(outputs, labels)
            accuracy = (outputs.argmax(dim=1) == labels).float().mean().item()
            running_accuracy += accuracy * inputs.size(0)
            
            # 5. Variational Pruning Rate Loss 
            kl_loss = KL_divergence(z, sigma_sq)

            # Combined VIB Loss Function
            total_loss = class_loss + current_beta * kl_loss

            total_loss.backward()
            optimizer.step()
            
            ce_running_loss += class_loss.item()
            kl_running_loss += kl_loss.item()


        metrics.add_epoch(epoch, 
                        ce_running_loss/len(train_loader), 
                        kl_running_loss/len(train_loader), 
                        current_beta, 
                        running_accuracy/len(train_loader))

        print(f'Epoch [{epoch+1:2}/{num_epochs}], Beta: {current_beta:.6f}, CE Loss: {ce_running_loss/len(train_loader):.4f}, KL Loss: {kl_running_loss/len(train_loader):.4f}')

    return metrics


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
            z = transmitter_model(inputs)
            z_hat = channel_model(z)
            outputs = receiver_model(z_hat)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    return accuracy