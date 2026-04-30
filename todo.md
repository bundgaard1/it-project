# Master's Project Checklist: Variational Information Bottleneck Simulation

### Phase 1: Setup & Data Prep
* [x] **Choose your dataset:** Pick either MNIST or CIFAR-10.
  * MNist
* [x] **Set up your framework:** Initialize a PyTorch or TensorFlow environment.
* [x] **Create data loaders:** Set up training and testing mini-batches for your chosen dataset.

### Phase 2: Build the Neural Network Architecture
* [x] **Code the On-device Network (Transmitter):** Build a feature extractor (e.g., a fully-connected layer for MNIST or a small ResNet/CNN for CIFAR-10). 
* [x] **Add the Power Constraint:** Ensure the final layer of your transmitter uses a `Tanh` activation function to constrain the peak transmit power to 1.
* [x] **Code the Channel Model:** Create a custom, non-trainable layer that simulates the wireless channel by taking the transmitted feature $z$ and adding Gaussian noise $\epsilon \sim \mathcal{N}(0, \sigma^{2}I)$. 
* [x] **Code the Server-based Network (Receiver):** Build the receiving network that takes the noisy feature vector $\hat{z}$ and outputs the final classification prediction $\hat{y}$.

### Phase 3: Implement the Custom Loss Function
* [x] **Code the Cross-Entropy Term:** Implement standard cross-entropy loss to measure how well the receiver classifies the image (this represents your distortion).
* [x] **Code the KL-Divergence Term:** Implement the Kullback-Leibler (KL) divergence penalty to measure and minimize the communication rate.
* [x] **Combine for VIB Loss:** Combine them into your total Variational Information Bottleneck (VIB) loss function, using the tunable hyperparameter $\beta$ to weight the KL-divergence term. (Manual configuration used instead of config files)

### Phase 4: Run the Experiments (The "Discoveries")
* [x] **Experiment 1 (Rate vs. Distortion):** Train your pipeline multiple times, changing the value of $\beta$ each time (e.g., test values between $10^{-4}$ and $10^{-2}$). Record how the classification accuracy drops as you force the network to compress the data more. (beta_sweep.py created in experiments/)
* [x] **Experiment 2 (Channel Robustness):** Test your trained models under different simulated channel conditions by adjusting the noise variance $\sigma^2$ to simulate PSNR levels like 10 dB, 15 dB, and 20 dB. (channel_robustness.py created in experiments/)
* [x] **Run the Baseline:** For comparison, train a standard Joint Source-Channel Coding (DeepJSCC) model using *only* cross-entropy loss. (deepjscc_baseline.py created in experiments/)

### Phase 5: Draft the Report
* [ ] **Plot the Tradeoff:** Create graphs showing Classification Accuracy vs. Communication Latency (or feature dimension) for your VIB method compared to the baseline.
* [ ] **Analyze the Noise Robustness:** Create a table showing how well your model maintains accuracy at low PSNR compared to the baseline.
* [ ] **Write it up:** Compile your methodology, math, and plots into the final report, making sure to report all the discoveries you have found (there is no page limit).



