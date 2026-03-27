import argparse
import yaml
from src.training import train_model
from data.loaders import get_data_loaders
from src.transmitter import Transmitter
from src.receiver import Receiver

def main(config_path):
    # Load configuration
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)

    # Initialize data loaders
    train_loader, test_loader = get_data_loaders(config['data'])

    # Initialize models
    transmitter = Transmitter(config['model'])
    receiver = Receiver(config['model'])

    # Train the model
    train_model(transmitter, receiver, train_loader, test_loader, config['training'])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the neural network experiment.")
    parser.add_argument('--config', type=str, default='configs/default.yaml', help='Path to the config file.')
    args = parser.parse_args()
    
    main(args.config)