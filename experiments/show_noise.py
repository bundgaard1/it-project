
import torch

from src.channel import ChannelModel
import matplotlib.pyplot as plt

if __name__ == "__main__":
    snr_db = [0, 3, 6, 10, 15, 20]
    z = torch.randn(1, 16)  # Batch size of 1, latent dimension of 16
    plt.figure(figsize=(12, 6))
    
    for i, snr in enumerate(snr_db):
        channel = ChannelModel(snr_db=snr)
        # Generate a sample input (latent representation)

        # Pass through the channel
        noisy_z = channel(z)

        plt.subplot(6, 1, i+1)
        plt.plot(noisy_z.squeeze().numpy(), marker='o')
        plt.plot(z.squeeze().numpy(), marker='x')
        plt.title(f"Noisy Latent Representation (SNR={snr} dB)")
        print(f"SNR: {snr} dB, Noise Variance: {channel.noise_var():.4f}")
        print(f"Noisy z: {noisy_z.squeeze().numpy()}"   )

    plt.show()
