import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE
from src.utils import get_mnist_dataloaders


def train_deepjscc(num_epochs=50, snr_db=50, latent_dim=20, num_train_points=5000):
    """
    Train DeepJSCC baseline model (beta=0, no KL term).
    Uses only cross-entropy loss for comparison with VIB.
    """
    print("\n" + "="*60)
    print("Training DeepJSCC Baseline (beta=0, no KL term)")
    print("="*60)

    transmitter_model = Transmitter(128, latent_dim)
    channel_model = ChannelModel(snr_db=snr_db)
    receiver_model = Receiver(latent_dim, 25, 10)

    train_loader, test_loader = get_mnist_dataloaders(
        batch_size=64, num_train_points=num_train_points
    )

    optimizer = torch.optim.Adam(
        list(transmitter_model.parameters()) + list(receiver_model.parameters()),
        lr=0.001
    )

    train_VFE(
        transmitter_model,
        receiver_model,
        channel_model,
        train_loader,
        optimizer,
        num_epochs=num_epochs,
        beta=0.0,
        beta_annealing=False
    )

    return transmitter_model, receiver_model, test_loader


def test_at_snrs(transmitter_model, receiver_model, test_loader, snr_values):
    """Test a trained model at different SNR values."""
    results = []

    for snr in snr_values:
        test_channel = ChannelModel(snr_db=snr)
        accuracy = evaluate_VFE(transmitter_model, receiver_model, test_channel, test_loader)
        results.append((snr, accuracy))

    return results


if __name__ == "__main__":
    snr_values = [0, 5, 10, 15, 20]
    latent_dim = 20

    transmitter_model, receiver_model, test_loader = train_deepjscc(
        num_epochs=50, snr_db=50, latent_dim=latent_dim
    )

    print("\nTesting DeepJSCC baseline at different SNR levels...")
    results = test_at_snrs(transmitter_model, receiver_model, test_loader, snr_values)

    print("\n" + "="*60)
    print("DeepJSCC Baseline Results")
    print("="*60)
    print("SNR (dB)\tAccuracy")
    print("-"*60)
    for snr, acc in results:
        print(f"{snr}\t\t{acc:.4f}")

    snrs, accuracies = zip(*results)
    plt.figure(figsize=(10, 6))
    plt.plot(snrs, accuracies, marker='o', label='DeepJSCC (β=0)', linewidth=2)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Classification Accuracy')
    plt.title('DeepJSCC Baseline: Accuracy vs SNR')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('./experiments/deepjscc_baseline_results.png', dpi=150)
    print("\nPlot saved to: ./experiments/deepjscc_baseline_results.png")
    plt.show()
