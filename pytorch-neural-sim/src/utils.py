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