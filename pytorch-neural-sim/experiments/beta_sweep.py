import torch
import numpy as np
import matplotlib.pyplot as plt
from src.training import train_model
from src.utils import load_data

def beta_sweep(beta_values, num_epochs=50):
    results = []

    for beta in beta_values:
        print(f"Running experiment with beta: {beta}")
        
        # Load data
        train_loader, test_loader = load_data()

        # Train the model with the current beta value
        accuracy = train_model(train_loader, test_loader, beta=beta, num_epochs=num_epochs)
        
        results.append((beta, accuracy))
    
    return results

def plot_results(results):
    betas, accuracies = zip(*results)
    
    plt.figure(figsize=(10, 5))
    plt.plot(betas, accuracies, marker='o')
    plt.title('Beta Sweep Results')
    plt.xlabel('Beta Value')
    plt.ylabel('Classification Accuracy')
    plt.xscale('log')
    plt.grid()
    plt.show()

if __name__ == "__main__":
    beta_values = np.logspace(-4, -2, num=5)
    results = beta_sweep(beta_values)
    plot_results(results)