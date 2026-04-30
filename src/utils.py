import torch


def log_metrics(metrics, filename='metrics.log'):
    with open(filename, 'a') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

def calculate_accuracy(predictions, labels):
    correct = (predictions.argmax(dim=1) == labels).float().sum()
    accuracy = correct / labels.size(0)
    return accuracy.item()

def visualize_metrics(metrics, title='Metrics Visualization'):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))
    for key, values in metrics.items():
        plt.plot(values, label=key)
    
    plt.title(title)
    plt.xlabel('Epochs')
    plt.ylabel('Values')
    plt.legend()
    plt.show()

def get_mnist_dataloaders(batch_size=64, num_train_points=None):
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    
    if num_train_points is not None:
        train_dataset = torch.utils.data.Subset(train_dataset, list(range(num_train_points)))

    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader