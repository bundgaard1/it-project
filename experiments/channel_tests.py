import torch
import numpy as np
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import Channel
from src.training import train_model
from utils import load_data

def test_channel_conditions(noise_levels, model, data_loader):
    results = {}
    for noise_level in noise_levels:
        channel = Channel(noise_level)
        receiver = Receiver()
        
        # Simulate the testing process
        accuracy = 0
        for inputs, labels in data_loader:
            transmitted_features = model.transmit(inputs)
            noisy_features = channel(transmitted_features)
            predictions = receiver.predict(noisy_features)
            accuracy += (predictions.argmax(dim=1) == labels).float().mean().item()
        
        results[noise_level] = accuracy / len(data_loader)
    
    return results

if __name__ == "__main__":
    # Load the model and data
    model = Transmitter()
    data_loader = load_data()
    
    # Define noise levels to test
    noise_levels = [0.1, 0.5, 1.0]  # Example noise levels
    results = test_channel_conditions(noise_levels, model, data_loader)
    
    # Print results
    for noise_level, accuracy in results.items():
        print(f"Noise Level: {noise_level}, Accuracy: {accuracy:.4f}")