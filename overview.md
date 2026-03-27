# Master's: Experimental Analysis of the Variational Information Bottleneck in Edge Inference

**Course Level:** Master's Course in Information Theory
**Group Size:**  Alone
**Format:** Written report detailing all discoveries, with no page limit
**Core Theme:** Simulating a task-oriented communication system using the Information Bottleneck principle.

---

## 1. The System Architecture (Transmitter $\rightarrow$ Channel $\rightarrow$ Receiver)
This project simulates a device-edge co-inference system where a mobile device communicates with an edge server. The pipeline consists of three main components:

* **The Transmitter (On-device Network):** This acts as the feature extractor and Joint Source-Channel Coding (JSCC) encoder.
* **The Channel:** The system utilizes a scalar Gaussian channel.
* **The Receiver (Server-based Network):** This network takes the noise-corrupted feature vector $\hat{z}$ and processes it to output the final inference result $\hat{y}$ (such as an image classification label).

---

## 2. The Information-Theoretic Loss Function
To ground the experiment in Information Theory, the neural network pipeline must be trained using the Variational Information Bottleneck (VIB) objective.

The training loop will optimize the following empirical loss function:
$$\mathcal{L}_{VIB}(\phi,\theta) \simeq \frac{1}{M}\sum_{m=1}^{M}\left\{\frac{1}{L}\sum_{l=1}^{L}[-\log q_{\theta}(y_{m}|\hat{z}_{m,l})] + \beta D_{KL}(p_{\phi}(\hat{z}|x_{m})||q(\hat{z}))\right\}$$

* **Distortion (Accuracy):** The first term is the cross-entropy loss, which maximizes the classification accuracy of the downstream task.
* **Rate (Compression):** The second term is the Kullback-Leibler (KL) divergence, which acts as a penalty to reduce the communication rate and prune redundant task-irrelevant information.
* **Tradeoff:** The parameter $\beta$ controls the specific rate-distortion tradeoff.

---

## 3. Experimental Variables (The "Discoveries")
To generate discoveries for the final report, the experiment will manipulate two primary variables:

* **Adjusting the Channel Noise (PSNR):** By changing the noise variance $\sigma^2$, the experiment simulates different channel conditions. The Peak Signal-to-Noise Ratio is calculated as $\text{PSNR} = 10 \log_{10}(P/\sigma^2)$.
* **Adjusting the Tradeoff Parameter ($\beta$):** By sweeping the value of $\beta$ (e.g., across a range of $10^{-4}$ to $10^{-2}$), the network is forced to prioritize either higher classification accuracy or lower communication overhead.

---

## 4. Deliverables for the Report
The written report will detail the findings from the simulation, focusing on the following key metrics:

* **Rate-Distortion Curves:** Plotting the classification accuracy against the communication latency to visualize the tradeoff.
* **Robustness to Noise:** Analyzing how the classification accuracy degrades as the PSNR decreases, demonstrating the inherent resilience of the Information Bottleneck framework.

---
### References
# Core Paper Summaries & Mathematical Implementation

## 1. Semantic Communications Based on Adaptive Generative Models 
* **Meaning Over Symbols:** Semantic communication abandons the traditional goal of recovering exact transmitted symbols, focusing instead on recovering a message that is semantically equivalent to the source.
* **Generative Compression:** The system uses probabilistic generative models (like Variational Autoencoders) to extract and transmit a low-dimensional "latent space" representation of the data.
* **Dynamic Bottleneck:** It utilizes the Information Bottleneck principle to adapt the amount of transmitted information online, adjusting to the wireless channel state to balance transmit power, accuracy, and delay.

## 2. Learning Task-Oriented Communication for Edge Inference 
* **Task-Oriented Edge Inference:** Instead of sending raw data for full reconstruction, a mobile device extracts and transmits only the feature vector necessary for the server to perform a specific downstream task, like image classification.
* **Sparsity via Variational Approximation (VFE):** To make the math computable, it uses a Variational Information Bottleneck (VIB) with a log-uniform prior distribution; this naturally identifies and prunes redundant, task-irrelevant dimensions to save bandwidth.
* **Adaptive Variable-Length Encoding (VL-VFE):** The framework uses dynamic neural networks to adjust the length of the transmitted feature vector based on channel conditions, activating more dimensions when the channel is noisy and fewer when it is clear.

---

## 3. The Core Equations & How You Will Use Them

To actually build this device-edge co-inference simulation in PyTorch or TensorFlow, you will rely on three primary equations.

### Equation 1: The Channel Noise Model
$$\hat{z} = z + \epsilon$$
*(where $\epsilon \sim \mathcal{N}(0, \sigma^{2}I)$)* 

* **How you will use it:** This is the mathematical representation of your wireless channel. In your code, `z` is the output tensor from your transmitter (device) network. You will generate a tensor of random Gaussian noise `epsilon` with a mean of $0$ and a variance of $\sigma^2$, and simply add it to `z` during the forward pass. The result, `z_hat`, is what gets passed to the receiver (server) network.

### Equation 2: PSNR to Noise Variance Calculation
$$\text{PSNR} = 10 \log_{10}\left(\frac{P}{\sigma^2}\right)$$


* **How you will use it:** You want to test your network at different noise levels (e.g., 10 dB, 15 dB, 20 dB). Because you will use a `Tanh` activation function at the end of your transmitter, your peak transmit power $P$ is constrained to $1$. You will rearrange this equation in your Python code to solve for $\sigma^2$ based on your target PSNR: $\sigma = \sqrt{10^{(-\text{PSNR}/10)}}$. You then plug this $\sigma$ into Equation 1.

### Equation 3: The Empirical VIB Loss Function

$$\mathcal{L}_{VIB}(\phi,\theta) \simeq \frac{1}{M}\sum_{m=1}^{M}\left\{\frac{1}{L}\sum_{l=1}^{L}[-\log q_{\theta}(y_{m}|\hat{z}_{m,l})] + \beta D_{KL}(p_{\phi}(\hat{z}|x_{m})||q(\hat{z}))\right\}$$


* **How you will use it:** This is your custom PyTorch training loss function that replaces standard cross-entropy. 
    * $ is just the standard Cross-Entropy Loss between your network's prediction and the true label.
    * The **second term** $D_{KL}(...)$ is the Kullback-Leibler divergence penalty. You will calculate this based on the variance of your latent variables. 
    * You will multiply the KL term by $\beta$ and add it to the Cross-Entropy loss. By changing $\beta$ in your training loop, you force the network to either compress the data harder (higher $\beta$) or focus on accuracy (lower $\beta$).