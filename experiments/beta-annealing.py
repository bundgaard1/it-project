import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transmitter import Transmitter
from src.receiver import Receiver
from src.channel import ChannelModel
from src.training import evaluate_VFE, train_VFE
from src.utils import get_mnist_dataloaders


def beta_anealing_test(beta_values, num_epochs=50, snr_db=50, latent_dim=20, num_train_points=5000):
    results = []
    
    for annealing in [0, 10, 20]:
        for beta in beta_values:
            print(f"\nRunning experiment with beta: {beta}, annealing: {annealing}")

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

            metrics = train_VFE(
                transmitter_model,
                receiver_model,
                channel_model,
                train_loader,
                optimizer,
                num_epochs=num_epochs,
                beta=beta,
                beta_annealing=annealing
            )

            accuracy = evaluate_VFE(transmitter_model, receiver_model, channel_model, test_loader)
            
            results.append((beta, annealing, accuracy, metrics.ce_loss, metrics.kl_loss))

    return results


if __name__ == "__main__":
    beta_values = [1e-1]  #np.logspace(-4, -2, 1)
    results = beta_anealing_test(beta_values, num_epochs=20, snr_db=10, latent_dim=16)

    betas, annealing, accuracies, ce_losses, kl_losses = zip(*results)
    fig, ax = plt.subplots(2,1,figsize=(10, 6))
    print("\nResults:")
    for beta, annealing, acc, ce_loss, kl_loss in results:
        print(f"Beta: {beta:.6f}, Annealing: {annealing}, Accuracy: {acc:.4f}")

        ax[0].plot(ce_loss, label=f"CE Loss (β={beta:.6f}, annealing={annealing})")
        ax[1].plot(kl_loss, label=f"KL Loss (β={beta:.6f}, annealing={annealing})")


    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Loss")
    ax[0].legend()
    ax[1].legend()
    plt.show()
