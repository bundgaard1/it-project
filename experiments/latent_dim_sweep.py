from cProfile import label
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE, KL_divergence
from src.utils import get_mnist_dataloaders


def train_and_eval(latent_dim, beta, snr_db, num_epochs=50, num_train_points=5000):
    transmitter = Transmitter(128, latent_dim)
    channel = ChannelModel(snr_db=snr_db)
    receiver = Receiver(latent_dim, 25, 10)

    train_loader, test_loader = get_mnist_dataloaders(
        batch_size=64, num_train_points=num_train_points
    )

    optimizer = torch.optim.Adam(
        list(transmitter.parameters()) + list(receiver.parameters()),
        lr=0.001
    )

    metrics = train_VFE(
        transmitter, receiver, channel, train_loader, optimizer,
        num_epochs=num_epochs, beta=beta, beta_annealing=20
    )

    accuracy = evaluate_VFE(transmitter, receiver, channel, test_loader)

    final_kl = metrics.kl_loss[-1] if metrics.kl_loss else 0.0
    final_ce = metrics.ce_loss[-1] if metrics.ce_loss else 0.0

    return accuracy, final_kl, final_ce


if __name__ == "__main__":
    latent_dims = [4, 8, 16]
    snr_db = 5

    betas = np.logspace(-3, -1, 4)
    betas = np.append(betas, 0.0)  # Add DeepJSCC baseline with beta=0

    results = {}
    for beta in betas:
        label = f"β={beta:.4f}" if beta > 0 else "DeepJSCC (β=0)"
        print(f"\n{'='*70}")
        print(f"Method: {label}")
        print(f"{'='*70}")
        accs = []
        kls = []
        ces = []

        for latent_dim in latent_dims:
            print(f"\n  Latent dim: {latent_dim}, β={beta:.6f}")
            acc, kl, ce = train_and_eval(latent_dim, beta, snr_db, num_epochs=50)
            accs.append(acc)
            kls.append(kl)
            ces.append(ce)
            print(f"  Accuracy: {acc:.4f}, KL: {kl:.4f}, CE: {ce:.4f}")

        results[beta] = {
            "accuracies": accs,
            "kl_losses": kls,
            "ce_losses": ces,
            "label": label,
        }

    print(f"\n{'='*70}")
    print("Results saved to ./experiments/latent_dim_sweep_results.png")
    print(f"{'='*70}")

    print("\nSummary:")
    header = f"{'Latent Dim':>10}"
    for beta in betas:
        header += f" | {beta:>20.4f}"
    header += f" | {'DeepJSCC Acc':>13}"
    print(header)
    print("-" * (11 + 23 * len(betas)))
    for i, ld in enumerate(latent_dims):
        row = f"{ld:>10}"
        for beta in betas:
            acc = results[beta]["accuracies"][i]
            row += f" | {acc:>20.4f}"
        dj_acc = results[0.0]["accuracies"][i]
        row += f" | {dj_acc:>13.4f}"
        print(row)

    plt.show()
