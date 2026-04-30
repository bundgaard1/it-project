import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE
from src.utils import get_mnist_dataloaders


def beta_sweep(beta_values, num_epochs=50, snr_db=50, latent_dim=20, num_train_points=5000):
    results = []

    for beta in beta_values:
        print(f"\nRunning experiment with beta: {beta}")

        transmitter_model = Transmitter(128, latent_dim)
        channel_model = ChannelModel(snr_db=snr_db)
        receiver_model = Receiver(latent_dim, 25, 10)

        train_loader, test_loader = get_mnist_dataloaders(
            batch_size=64, num_train_points=num_train_points
        )

        optimizer = torch.optim.Adam(
            list(transmitter_model.parameters()) + list(receiver_model.parameters()),
            lr=0.003
        )

        train_VFE(
            transmitter_model,
            receiver_model,
            channel_model,
            train_loader,
            optimizer,
            num_epochs=num_epochs,
            beta=beta
        )

        accuracy = evaluate_VFE(transmitter_model, receiver_model, channel_model, test_loader)
        results.append((beta, accuracy))

    return results


if __name__ == "__main__":
    beta_values = np.logspace(-4, -2, num=5)
    print(f"Beta values to sweep: {beta_values}")

    results = beta_sweep(beta_values, num_epochs=50, snr_db=50, latent_dim=20)

    betas, accuracies = zip(*results)

    plt.figure(figsize=(10, 6))
    plt.plot(betas, accuracies, marker='o')
    plt.xscale('log')
    plt.xlabel('Beta')
    plt.ylabel('Classification Accuracy')
    plt.title('Rate vs. Distortion: Accuracy vs. Beta')
    plt.grid(True, alpha=0.3)
    plt.savefig('./experiments/beta_sweep_results.png', dpi=150)
    plt.show()

    print("\nResults:")
    for beta, acc in results:
        print(f"Beta: {beta:.6f}, Accuracy: {acc:.4f}")
