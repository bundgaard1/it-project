# PyTorch Neural Simulation

This project implements a neural network simulation using the Variational Information Bottleneck framework. The goal is to explore the trade-offs between rate and distortion in communication systems, particularly in the context of deep learning and wireless communication.

## Project Structure

```
pytorch-neural-sim
├── configs
│   └── default.yaml          # Configuration settings for hyperparameters and model settings
├── data
│   ├── __init__.py          # Marks the data directory as a Python package
│   └── loaders.py           # Functions for loading datasets and creating data loaders
├── experiments
│   ├── beta_sweep.py        # Scripts for varying the beta parameter in experiments
│   └── channel_tests.py      # Scripts for testing model performance under different channel conditions
├── scripts
│   └── run_experiment.py     # Main entry point for running experiments
├── src
│   ├── __init__.py          # Marks the src directory as a Python package
│   ├── channel.py           # Defines the channel model simulating noise effects
│   ├── receiver.py          # Implements the receiver network for predictions
│   ├── transmitter.py       # Defines the transmitter network with feature extraction
│   ├── training.py          # Functions for training the neural network
│   └── utils.py             # Utility functions for logging, metrics, and visualization
├── requirements.txt          # Lists project dependencies
├── README.md                 # Documentation for setup, usage, and project overview
└── setup.cfg                 # Configuration settings for packaging and distribution
```

## Setup Instructions

1. Clone the repository:
   ```
   git clone <repository-url>
   cd pytorch-neural-sim
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Configure your settings in `configs/default.yaml` as needed.

## Usage

To run experiments, use the `scripts/run_experiment.py` script. You can modify the parameters in the configuration file or directly in the script to suit your needs.

## Overview

This project aims to investigate the performance of neural networks in communication scenarios, focusing on how different configurations affect the accuracy and efficiency of data transmission. The experiments will provide insights into the balance between compression and fidelity in deep learning applications.