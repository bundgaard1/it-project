import torch
import numpy as np
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE
from src.utils import get_mnist_dataloaders

if __name__ == "__main__":
    
    transmitter_model = Transmitter(128, 20)
    channel_model = ChannelModel(snr_db=50)
    receiver_model = Receiver(20, 25, 10)
    
    train_loader, test_loader = get_mnist_dataloaders(num_train_points=5000)
    
    optimizer = torch.optim.Adam(
        list(transmitter_model.parameters()) + list(receiver_model.parameters()),
        lr=0.003
    )
    train_VFE(transmitter_model, receiver_model, channel_model, train_loader, optimizer, num_epochs=10)
    evaluate_VFE(transmitter_model, receiver_model, channel_model, test_loader)
