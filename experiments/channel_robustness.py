import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE
from src.utils import get_mnist_dataloaders


def channel_robustness_test(beta_values, snr_values, num_epochs=50, latent_dim=20, num_train_points=5000):
    """
    Train VIB models with different beta values and test at different SNR levels.

    Returns:
        dict: {beta: [(snr, accuracy), ...], ...}
    """
    results = {beta: [] for beta in beta_values}

    for beta in beta_values:
        print(f"\n{'='*60}")
        print(f"Training model with beta={beta}")
        print(f"{'='*60}")

        transmitter_model = Transmitter(128, latent_dim)
        channel_model = ChannelModel(snr_db=50)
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
            target_beta=beta
        )

        print(f"\nTesting model (beta={beta}) at different SNR levels...")
        for snr in snr_values:
            test_channel = ChannelModel(snr_db=snr)
            accuracy = evaluate_VFE(transmitter_model, receiver_model, test_channel, test_loader)
            results[beta].append((snr, accuracy))
            print(f"  SNR: {snr} dB -> Accuracy: {accuracy:.4f}")

    return results


def plot_channel_robustness(results, save_path='./experiments/channel_robustness_results.png'):
    plt.figure(figsize=(10, 6))

    for beta, snr_acc_pairs in results.items():
        snrs, accuracies = zip(*snr_acc_pairs)
        plt.plot(snrs, accuracies, marker='o', label=f'β={beta:.0e}')

    plt.xlabel('SNR (dB)')
    plt.ylabel('Classification Accuracy')
    plt.title('Channel Robustness: Accuracy vs SNR for Different β Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    beta_values = np.logspace(-4, -2, num=5)
    snr_values = [10, 15, 20]

    print("Starting Channel Robustness Experiment")
    print(f"Beta values: {beta_values}")
    print(f"SNR values: {snr_values}")

    results = channel_robustness_test(beta_values, snr_values, num_epochs=50, latent_dim=20)

    print("\n" + "="*60)
    print("RESULTS TABLE")
    print("="*60)
    print("Beta\tSNR (dB)\tAccuracy")
    print("-"*60)
    for beta, snr_acc_pairs in results.items():
        for snr, acc in snr_acc_pairs:
            print(f"{beta:.6f}\t{snr}\t\t{acc:.4f}")

    plot_channel_robustness(results)
