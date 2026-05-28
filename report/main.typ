#import "style.typ": report
#import "@preview/subpar:0.2.2"

#show: report.with(
  title: [Applying Information-Bottleneck Principles for Semantic Communication Systems],
  subtitle: [Information Theory Project Report | Topic 3],
  authors: (
    ( name: "Mathias Jørgensen", id:[202208254]),
  ),
  figure-supplement: [Fig.],
  bibliography: bibliography("refs.bib")
)

= Introduction

Traditional wireless networks optimize for reliable signal reconstruction at the receiver. However, edge-intelligence applications often only require a specific downstream task, such as classification, rather than raw data recovery.To achieve this efficiently, the Information Bottleneck (IB) principle maximizes task-relevant information while compressing away source redundancies. In this project, we build directly upon the device-edge co-inference framework introduced by Shao et al. @shao2023learningtaskorientedcommunicationedge. While their approach utilizes a Variational Feature Encoding mechanism to prune channels structurally, our system focuses on regulating information density by systematically tuning the IB Lagrangian multiplier $beta$. Operating over a noisy Gaussian channel with MNIST data, we evaluate the system's rate-distortion tradeoffs, map the absolute limits of semantic compression, and compare performance directly against a standard Deep Joint Source-Channel Coding (DeepJSCC) baseline @Bourtsoulatze_2019.

= System Model and Problem Description
== System Model

We consider a communication system operating over a device-edge co-inference framework, splitting an end-to-end inference task between a resource-constrained mobile device (transmitter) and an edge server (receiver). 

The source data $x$ and its corresponding ground-truth label $y$ are realized from a joint distribution $p(x, y)$ of the random variables $(X, Y)$. The generated latent representation, the noise-corrupted channel output, and the final inference prediction are denoted by the random variables $Z$, $hat(Z)$, and $hat(Y)$, respectively. These variables form a directed probabilistic graphical model governed by the following Markov chain:

$ Y -> X -> Z -> hat(Z) -> hat(Y) $ <eq:markov-chain>

The joint conditional distribution of the system factorizes according to the chain rule of probabilities as:

$ p(hat(y), hat(z), z | x) = p_theta (hat(y) | hat(z)) p_("channel")(hat(z) | z) p_phi (z | x) $ <eq:factorization>

where $phi$ and $theta$ represent the trainable structural parameters of the transmitter and receiver neural networks, respectively.

#import "system-mode.typ": system-diagram

#place(
  bottom,
  float: true,
  scope: "parent",
  figure(
  system-diagram,
    caption: [Diagram of the device-edge co-inference system architecture. The on-device network encodes the input data $X$ into a latent feature vector $Z$, which is transmitted over an AWGN channel to the edge server. The server-based network processes the corrupted observation $hat(Z)$ to produce the final inference output $hat(Y)$.],
  )
)

The on-device network is parameterized by $phi$, defining the conditional distribution $p_phi (z | x)$. This module acts as a Joint Source-Channel Coding (JSCC) encoder that maps high-dimensional source data directly to channel input symbols $z in RR^d$. In our implementation, this is parameterized as a deep feedforward network mapping a flattened MNIST image $x in RR^(784)$ to a latent space $z in RR^d$. The output layer utilizes a $tanh$ activation function to naturally bound the output range to $[-1, 1]$, strictly enforcing a peak transmit power constraint of $z_i^2 <= P$ (where $P = 1$) for all dimensions $i = 1, dots, d$.

The wireless physical layer is modeled as a memoryless, non-trainable Additive White Gaussian Noise (AWGN) channel with the transfer function:

$ hat(z) = z + epsilon, quad epsilon ~ cal(N)(0, sigma^2 I) $ <eq:channel-model>

where $epsilon$ represents the stochastic channel noise vector sampled from a zero-mean Gaussian distribution. Given the peak power constraint $P = 1$, the channel quality is uniquely parameterized by its Peak Signal-to-Noise Ratio (PSNR), defined in decibels (dB) as:

$ "PSNR" = 10 log_10 (P / sigma^2) = -10 log_10(sigma^2) $ <eq:psnr>

Finally, the edge-server network leverages the corrupted channel observations $hat(z)$ to compute the conditional distribution $p_theta (hat(y) | hat(z))$. This network is parameterized by $theta$, mapping the received feature vector directly to class logits to complete the downstream inference task without reconstructing the raw source data.

== Problem Description

The core challenge in this co-inference architecture is the simultaneous optimization of transmission efficiency and inference accuracy under stringent communication constraints. Rather than optimizing for full signal reconstruction, this scheme aims to maximize mutual information regarding the target variable $Y$ while compressing the source observation $X$ as much as possible to conserve channel bandwidth.

Formally, we aim to design an end-to-end communication scheme that optimizes three conflicting objectives:
1. *Maximize Task Accuracy:* Maximize the predictive performance of the edge server classifier by preserving the critical information shared between $hat(Z)$ and $Y$.
2. *Minimize Rate:* Minimize the amount of information transmitted over the AWGN channel by maximizing the compression of $X$ into $hat(Z)$.
3. *Channel Robustness:* Ensure the latent representations developed by the encoder remain resilient against channel noise scales ($sigma^2$) during inference.

This optimization trade-off is governed directly by the classic Information Bottleneck (IB) Lagrangian formulation, where we try to formulate as an optimization problem that minimizes the rfollowing objective function:

$ cal(L)_"IB" = I(X; hat(Z)) - beta I(hat(Z); Y) $ <eq:ib-loss>

where $beta > 0$ serves as the operational trade-off parameter balancing strict compression against target variable preservation. Under this minimization framework, the objective actively pressures the system to reduce the communication rate $I(X; hat(Z))$. Concurrently, minimizing the negative task information term, $-beta I(hat(Z); Y)$, is mathematically equivalent to minimizing the conditional entropy $H(Y | hat(Z))$, thereby minimizing the uncertainty of our downstream inference task.

== Baseline: Deep Joint Source-Channel Coding (DeepJSCC)

To evaluate the performance of our system, we compare it against a standard Deep Joint Source-Channel Coding (DeepJSCC) baseline. 

For a fair and balanced comparison, both networks use identical layer configurations and are trained end-to-end to maximize downstream classification accuracy via a cross-entropy task loss. The operational difference is defined by how they manage communication throughput:

- *DeepJSCC Baseline:* The network maps the input data $x$ directly to the channel symbols $z$ via a fixed-dimensional bottleneck. The communication rate is entirely static, dictated explicitly by the chosen physical output layer dimension $n$. It possesses no objective mechanism to penalize redundancy during training.
- *Information Bottleneck Scheme:* Our network optimizes @eq:ib-loss, where the inclusion of the rate penalty $I(X; hat(Z))$ actively pressures the encoder to compress statistical redundancies out of the latent space. This allows the network to maintain high classification accuracy with minimal required channel throughput, achieving a cleaner rate-distortion curve.

= Methodology

== Variational Reformulation
Direct optimization of the Information Bottleneck objective is computationally prohibitive due to the intractable high-dimensional integrals required to compute the true marginal $p(hat(z)) = integral p(x)p_phi (hat(z)|x) d x$ and task posterior $p(y|hat(z)) = integral p(x,y)p_phi (hat(z)|x) / p(hat(z)) d x$. To resolve this, we introduce a server-side variational classifier $q_theta (y|hat(z))$ to approximate $p(y|hat(z))$, and a parameter-free marginal density $q(hat(z))$ to approximate $p(hat(z))$. This constructs a tractable variational upper bound:

$ cal(L)_"VIB" (phi, theta) = E_(p(x,y)) { E_(p_phi (hat(z)|x)) [-log q_theta (y|hat(z))] \ + beta D_"KL" [p_phi (hat(z)|x) || q(hat(z))] } $ <eq:vib-bound>

Given a deterministic on-device mapping $z(x; phi)$ under an AWGN channel with noise variance $sigma^2$, the conditional distribution simplifies to the Gaussian density $p_phi (hat(z)|x) = cal(N)(hat(z)| z, sigma^2 I)$. Utilizing the reparameterization trick and sampling over a mini-batch of size $M$ with $L$ noise realizations per sample, the empirical training loss becomes:

$ cal(L)_"VIB" (phi, theta) approx 1/M sum_(m=1)^M { 1/L sum_(l=1)^L [-log q_theta (y_m | hat(z)_(m,l))] \ + beta D_"KL"[p_phi (hat(z)|x_m) || q(hat(z))] } $ <eq:empirical-vib>

where $hat(z)_(m,l) = z_m + epsilon_(m,l)$ and $epsilon_(m,l) ~ cal(N)(0, sigma^2 I)$.

== Rate Control and Feature Compression

While the variational upper bound penalizes informational redundancy, its behavior is governed by modeling our transmitted signals against a zero-mean, identity-covariance Gaussian prior. Under a noisy channel, the communication rate becomes the statistical distance between the transmitted feature distribution and this clean prior.

Rather than using an explicit mask to prune dimensions structurally, we regulate throughput implicitly by adjusting the Lagrangian multiplier $beta$. A large $beta$ aggressively penalizes the magnitude and variance of the transmitted symbols. Because low-magnitude signals are easily drowned out by physical channel noise, the encoder is forced to maximize its information density. This ensures that only the most robust, highly-concentrated semantic features leverage the available channel capacity.


== Numerical Stability and Bounded Variational Approximation

Directly minimizing a continuous rate penalty alongside a hard peak power constraint presents unique numerical optimization challenges. Because our encoder utilizes a $tanh$ activation layer to enforce a physical peak power limit ($z_i^2 <= 1$), the latent features are strictly bounded. Under aggressive $beta$ compression pressure or severe noise regimes ($sigma^2 >> 1$), standard continuous VIB objectives can cause vanishing gradients or optimization plateaus because the network cannot scale $z_i$ arbitrarily.

To ensure stable gradient flow, we employ a localized numerical approximation for the coordinate-wise divergence penalty based on the signal-to-noise ratio parameter $alpha_i = sigma^2 / z_i^2$. We approximate the penalty trajectory using a smooth, parameterized sigmoid function:

$ cal(L)_"rate" approx k_1 sigma(k_2 + k_3 log alpha_i) - 1/2 log(1 + alpha_i^(-1)) + C $ <eq:kl-approx>

where $sigma(dot)$ represents the standard logistic sigmoid function, $C$ is a normalization constant to maintain a positive penalty, and the structural constants are set to $k_1 = 0.63576$, $k_2 = 1.87320$, and $k_3 = 1.48695$@molchanov2017variationaldropoutsparsifiesdeep. 

This formulation provides two distinct operational advantages. First, the logarithmic scaling of $alpha_i$ prevents gradient explosion under extreme noise. Second, the sigmoidal bounds act like a smooth information switch: when a feature dimension's contribution to the task loss drops below the compression threshold dictated by $beta$, the approximation drives its effective gradient toward zero, safely freezing the unneeded dimension without destabilizing the rest of the network.

= Experiments

== Experimental Setup

/ Datasets: 
We utilize the MNIST dataset as our evaluation benchmark, which contains 70,000 grayscale images of handwritten digits (0–9) at a resolution of 28x28 pixels. The data is partitioned into a training set of 60,000 examples and an evaluation test set of 10,000 examples. Each image vector $x in RR^(784)$ is normalized to a $[0, 1]$ range before being flattened and fed into the communication pipeline.

/ Baselines and Alternative Schemes:
- *DeepJSCC Baseline:* A standard Deep Joint Source-Channel Coding network configured without an information bottleneck penalty ($beta = 0$). The network is trained end-to-end solely to minimize the downstream cross-entropy classification loss. Because it lacks a rate regularizer, its transmission rate is static and entirely dictated by the fixed physical layer bottleneck dimension $d$.
- *Information Bottleneck (VIB) Scheme:* Our proposed system, which minimizes the empirical VIB loss in @eq:empirical-vib. It shares an identical structural neural network configuration with the DeepJSCC baseline but actively compresses the latent space by scaling the rate penalty via the Lagrangian multiplier $beta$.

/ Evaluation Metrics:
The system is evaluated based on its operational rate-distortion profile. For our downstream classification task, system distortion is captured via classification error (reported as Top-1 Accuracy on the test set). The communication transmission rate is measured using the total number of unpruned, active channel dimensions $d$ utilized during transmission. A lower dimension counts as a tighter rate constraint, testing the system's semantic efficiency.

/ Network Architectures and Hyperparameters:
The on-device transmitter is parameterized as a fully-connected deep neural network: $784 -> 128 -> d$, where the final output layer uses a $tanh$ activation function to bound the peak transmit power to $P = 1$. The edge-server receiver mirrors this architecture, mapping the corrupted channel vector $hat(z) in RR^d$ back to class space via a $d -> 25 -> 10$ MLP structure ending in a Softmax activation for classification. 

All configurations are trained using the Adam optimizer of $M=32$ and a base learning rate of $eta = 10^(-3)$. The channel noise variance $sigma^2$ is fixed during training to match the target evaluated Peak Signal-to-Noise Ratio (PSNR).
== Beta Annealing

In the course notes there is a remark on beta-annealing, highlighting that a useful optimization strategy is deterministic annealing: solve the problem for a small $beta$, then slowly increase $beta$ and reuse the previous solution as initialization. I tested this:

The empirical results are illustrated in @fig:beta-annealing, tracking both the cross-entropy (CE) task loss and the Kullback-Leibler (KL) divergence regularizer over 20 epochs with a target $beta = 0.1$.

#figure(
  placement: auto,
  image("figures/beta-annealing.png", width: 100%),
  caption: [Evaluation of deterministic $beta$-annealing schedules on Cross-Entropy and KL Loss trajectories. $a$ is the number of epochs over which $beta$ is linearly scaled from 0 to 0.1.],
) <fig:beta-annealing>

As observed, omitting the annealing schedule (`annealing=0`) completely cripples the network's optimization path, stranding the model at a poor cross-entropy loss plateau with a final task accuracy of only 30.0%. This happens because a rigid $beta = 0.1$ applies immediate, overwhelming compression pressure at epoch 0. The encoder aggressively prunes feature dimensions before the network can discover stable, meaningful task representations, trapping the parameters in a poor local minimum.

Implementing an annealing schedule alters this behavior. When annealing is active, $beta$ starts near zero, allowing the model to initially focus entirely on the classification task. This causes an initial spike in the KL Loss (bottom plot) as the encoder freely utilizes the latent space. As $beta$ is gradually scaled up, the compression penalty takes effect, steadily driving the KL divergence down and squeezing out informational redundancies. 

Slowing down this compression phase yields noticeable rewards: the 20-epoch schedule achieves the lowest overall cross-entropy loss, boosting final classification accuracy to 88.9% compared to 87.5% for the 10-epoch variant. This confirms that deterministic annealing is vital for escaping bad local minima when training with an explicit information bottleneck penalty.




== Rate-Distortion Tradeoffs

To evaluate the performance of the system under explicit transmission constraints, we analyze the classification accuracy across varying latent space dimensions (which directly determine the transmission rate). We compare the baseline DeepJSCC system ($beta = 0$) against the Information Bottleneck system optimized with the best performing hyperparameter $beta$. The empirical curves for noisy channels at $5" dB"$ and $10" dB"$ SNR are displayed in @fig:rate-distortion, with performance scaling even higher as the channel quality increases to $20" dB"$.

#place(
  bottom,
  float: true,
  scope: "parent",
  subpar.grid(
    figure(
      image("figures/rd5.png", width: 100%),
      caption: [SNR=5dB],
    ), <fig:rate-distortion>,
    figure(
      image("figures/rd10.png", width: 100%),
      caption: [SNR=10dB],
    ), <fig:rate-distortion2>,
        figure(
      image("figures/rd20.png", width: 100%),
      caption: [SNR=20dB],
    ), <fig:rate-distortion3>,
    columns: (1fr, 1fr, 1fr),
    caption: [Rate-Distortion curves comparing the Information Bottleneck scheme against a DeepJSCC baseline across varying SNR levels.],
    label: <full>,
  )
)


Several key insights can be gathered from the experimental results:

- *Low-Rate Efficiency:* The impact of the information bottleneck regularization is most prominent at tight, low-dimensional constraints (e.g., a latent dimension of 4). In severe noise environments ($10" dB"$ SNR), the baseline DeepJSCC accuracy plummets toward 82.5%. In contrast, the bottleneck framework preserves a much higher accuracy of approximately 90% by optimizing $beta = 0.0215$. This demonstrates that enforcing a rate penalty during training forces the encoder to package robust, noise-resilient semantic features into the minimal available dimensions.
- *Diminishing Returns of Scale:* As the permitted latent dimension expands past 16, the accuracy curves for both frameworks begin to plateau and converge. When the transmission rate constraint is relaxed, the explicit compression pressure is less critical because the network has ample capacity to transmit information. This behavior is reflected in the optimal $beta$ parameters, which automatically scale down toward $beta = 0.0010$ as the dimension grows, prioritizing target information preservation over compression.
- *Channel Noise Sensitivity:* Comparing the two channel states demonstrates that the bottleneck formulation behaves like a regularizer that is explicitly tailored to the channel condition. When the noise level drops from $5" dB"$ to $10" dB"$, the framework consistently maintains a performance gap over standard DeepJSCC across nearly all dimensions. 
When the channel condition improves further to an optimal $20" dB"$ SNR, the classification accuracy climbs even higher, approaching the clean-channel upper bound. This shows that the framework provides reliable performance under static channel constraints and exhibits robust graceful degradation when encountered with severe physical layer noise.

=== Latent Space Visualization via t-SNE

To gain qualitative insight into how the latent spaces structure semantic information, we map the high-dimensional received feature vector $hat(z)$ to a two-dimensional plane using t-Distributed Stochastic Neighbor Embedding (t-SNE). The resulting visual embeddings for both the baseline DeepJSCC system and our Information Bottleneck framework are illustrated in @fig:tsne-visualization.

#place(
  top,
  float: true,
  scope: "parent",
  [#figure(
    image("figures/tsne.png", width: 80%),
    caption: [Two-dimensional t-SNE visualization of the received latent space feature clusters for DeepJSCC and the Information Bottleneck framework on the MNIST test set.],
  )<fig:tsne-visualization>,]
)
A comparison of the embedding plots reveals distinct properties in how the two frameworks structure data over a noisy channel:

- *Cluster Separation and Compactness:* Under identical channel noise conditions, the clusters generated by the Information Bottleneck system exhibit visibly higher intra-class compactness and cleaner geometric separation. While DeepJSCC manages to separate the digit classes broadly, its clusters display higher variance, fuzzy boundaries, and noticeable overlap—particularly among semantically or structurally similar digits.
- *Resilience to Channel Noise:* The explicit inclusion of the compression penalty $I(X; hat(Z))$ in the bottleneck loss function directly addresses this structural difference. By penalizing the retention of task-irrelevant source details, the encoder is discouraged from mapping variations in background noise, stroke width, or rotation that do not serve the classification objective. 

Consequently, the Information Bottleneck framework strips away non-semantic data variance before transmission. This leaves the receiver with a highly compressed representation that is far less vulnerable to channel noise perturbations, as demonstrated by the tightly grouped and clearly isolated semantic decision regions in the t-SNE space.

= Conclusion

In this work, we implemented and evaluated a device-edge co-inference framework grounded in the Variational Information Bottleneck (VIB) principle. By explicitly penalizing informational redundancy via the rate term $I(X; hat(Z))$, our architecture demonstrates performance advantages over traditional DeepJSCC baselines, particularly in highly constrained, low-rate transmission regimes. 

Our empirical investigations highlight three fundamental characteristics of task-oriented semantic communication:
1. *Information Density Scaling:* Enforcing a tight transmission rate constraints forces the encoder to maximize the information density per transmitted bit. Rather than reconstructing pixel-level variances, individual latent dimensions learn to encode global, semantically meaningful data traits essential to the classification task.
2. *Geometric Clustering for Noise Resilience:* The architectural pressure imposed by the trade-off parameter $\beta$ actively discourages the mapping of task-irrelevant source nuisances (such as stroke width or background variation). As confirmed by our t-SNE visualizations, this manifests as highly compact, well-separated latent space clusters that exhibit superior robustness against physical Additive White Gaussian Noise.
3. *Capacity vs. Resilience Tradeoffs:* We verified that the optimal selection of $\beta$ depends inherently on the physical layer signal-to-noise ratio (SNR). Clean channels favor low $\beta$ regimes to exploit channel capacity for precision, while degraded channels necessitate a higher $\beta$ to ensure semantic resilience. 


// Vigitg pointe: Du har ramt hovedet på sømmet! Det er en utrolig skarp og præcis intuition.Når du tvinger dit netværk til at køre med en lav Rate (f.eks. ved at have meget få latente dimensioner eller en høj $\beta$-værdi), svarer det til at give en forfatter besked på, at en hel roman skal koges ned til ét enkelt ord.For at overleve under det pres bliver netværket nødt til at maksimere informations-densiteten. Hver eneste bit i det latente rum skal arbejde ekstremt hårdt.Dette fænomen har nogle helt konkrete konsekvenser i dit netværk:1. Ekstrem semantisk meningsfuldhedVed lav Rate: Hver bit repræsenterer globale, massive træk ved dataet. En bit kan bestemme, om billedet er "et ansigt eller en bil". En anden bit bestemmer, om det er "mand eller kvinde". Hver bit bærer på maksimalt meget information, fordi der ikke er plads til spild.Ved høj Rate: Netværket bliver dovent. Fordi der er bits nok at tage af, kan det finde på at bruge en hel latent dimension på at huske, om en ligegyldig baggrundspixel i hjørnet er grå eller sort. Informations-densiteten per bit styrtdykker.2. Forbindelsen til klynge-dannelse (Clustering)Husk dine forelæsningsnoter om Blahut–Arimoto og Information Bottleneck, hvor der stod: "Small $\beta$ [hvilket svarer til lav Rate] gives very coarse compression".Når du tvinger informationstransporten per bit op i absolut højeste gear, tvinger du netværket til at klynge (clump) data sammen. Det har ikke råd til at huske de individuelle forskelle på 100 forskellige billeder af katte. Den ene bit, den har til rådighed, bliver nødt til bare at sige "Kat". Det skaber de her meget robuste, semantiske klynger i dit latente rum.3. Hvorfor det knækker til sidstSelvom informationen per bit er maksimal ved en lav Rate, rammer du på et tidspunkt den ultimative fysiske grænse (Shannon-grænsen).Selvom en bit er pakket med 100% ren, destilleret information, kan én bit stadig kun være enten 0 eller 1. Den kan maksimalt vælge mellem to tilstande. Så snart dit tasks sværhedsgrad (f.eks. at klassificere 10 forskellige cifre i MNIST) kræver mere information, end de tilgængelige bits fysisk kan rumme – uanset hvor tætpakkede de er – så knækker filmen, og din distortion eksploderer (nøjagtigheden falder).Det er netop det, der gør Variational Information Bottleneck så smukt: Det er en matematisk søgen efter det perfekte kompromis, hvor hver bit presses til sit absolut yderste, lige indtil det punkt hvor nøjagtigheden begynder at lide under det.


// SNR NiveauOptimal β VærdiHvorfor?Høj SNR (20 dB)(Meget ren kanal)Lille $\beta$(Høj Rate)Kanalen er ren, så du kan tillade en høj Rate. En lille $\beta$ lader encoderen sende masser af detaljeret information igennem til decoderen, hvilket maksimerer nøjagtigheden.Lav SNR (5 dB)(Meget støjet kanal)Stor $\beta$(Lav Rate)Kanalen er kaotisk. En stor $\beta$ tvinger encoderen til kun at sende de mest robuste, tætpakkede og støj-resistente hovedtræk igennem, hvilket beskytter signalet mod at drukne.

// Sammenfatning: Modstandsdygtighed vs. KapacitetDet handler i bund og grund om balancen mellem kapacitet og modstandsdygtighed:Ved høj SNR vil du have kapacitet (lille $\beta$ $\rightarrow$ høj Rate).Ved lav SNR vil du have modstandsdygtighed (stor $\beta$ $\rightarrow$ lav Rate, høj informations-densitet).<