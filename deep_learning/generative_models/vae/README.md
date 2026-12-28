# From Autoencoder to Beta-VAE

**Source**: [From Autoencoder to Beta-VAE — Lilian Weng (2018)](https://github.io)

- Neural compression and generative framework mapping input $x$ into a structured latent representation $z$ via an **Encoder** ( $q_\phi(z|x)$ ) and reconstructing it via a **Decoder** ( $p_\theta(x|z)$ )
- **Classical Autoencoders** (deterministic bottleneck, minimizing reconstruction loss $\|x - f_\theta(g_\phi(x))\|_2^2$):
  - **Denoising Autoencoder (DAE)**: corrupts input $x \to \tilde{x}$ (e.g., Gaussian noise or masking) and trains the network to recover clean $x$, preventing identity mapping
  - **Sparse Autoencoder (SAE / $k$-Sparse)**: restricts hidden layer activations using KL divergence against a small sparsity parameter $\rho$ or by keeping only the top-$k$ activations
  - **Contractive Autoencoder (CAE)**: adds a Frobenius norm penalty on the encoder's Jacobian $\|\mathbf{J}_f(x)\|_F^2$ to make learned representations invariant to small local perturbations
- **Variational Autoencoder (VAE)**:
  $$\mathcal{L}_{\text{VAE}}(\theta, \phi) = -\mathbb{E}_{z \sim q_\phi(z|x)} [\log p_\theta(x|z)] + D_{\text{KL}}(q_\phi(z|x) \parallel p_\theta(z))$$
  - Replaces deterministic bottleneck with a continuous probabilistic distribution $q_\phi(z|x) = \mathcal{N}(\mu, \sigma^2 I)$ regularized toward a standard Gaussian prior $p_\theta(z) = \mathcal{N}(0, I)$
  - **Reparameterization Trick**: externalizes stochasticity via $\epsilon \sim \mathcal{N}(0, I)$ so gradients can flow through sampling: $z = \mu + \sigma \odot \epsilon$
- **Main training challenges**:
  - **Posterior collapse**: an overly expressive decoder (e.g., autoregressive) learns to reconstruct $x$ without using $z$, causing $q_\phi(z|x) \approx p_\theta(z)$ and driving $D_{\text{KL}} \to 0$
  - **KL-term balancing**: strong KL regularization early in training can suppress latent capacity; commonly mitigated via **KL annealing** (gradually increasing KL weight) or **free bits**
  - **Blurry outputs**: pixel-wise reconstruction objectives (MSE / BCE) average over multimodal data uncertainty, resulting in smoothed images compared to GANs
- **$\beta$-VAE (Disentangled Representations)**:
  $$\mathcal{L}_{\text{BETA}}(\theta, \phi) = -\mathbb{E}_{z \sim q_\phi(z|x)} [\log p_\theta(x|z)] + \beta D_{\text{KL}}(q_\phi(z|x) \parallel p_\theta(z))$$
  - Introduces hyperparameter $\beta > 1$ to enforce stronger pressure on the latent bottleneck, encouraging individual dimensions of $z$ to capture independent generative factors (e.g., pose, lighting, shape)
  - Creates a direct trade-off between **reconstruction fidelity** and **disentanglement quality**
- **VQ-VAE & VQ-VAE-2 (Discrete Latent Representations)**:
  $$\mathcal{L}_{\text{VQ}} = \log p(x \mid z_q(x)) + \|\text{sg}[z_e(x)] - e\|_2^2 + \beta \|z_e(x) - \text{sg}[e]\|_2^2$$
  - **VQ-VAE**: maps encoder outputs $z_e(x)$ to the nearest embedding vector $e_k$ in a discrete codebook via Euclidean distance; uses **straight-through gradient estimation** and updates the codebook via VQ loss or Exponential Moving Average (EMA)
  - **VQ-VAE-2**: introduces a two-level hierarchy (**Top** latent grid for global structure, **Bottom** latent grid conditioned on top for local textures) and trains two autoregressive priors (**PixelSNAIL**) for high-resolution image synthesis
- **TD-VAE (Temporal Difference VAE)**:
  - Extends VAE to sequential state-space modeling using recurrent **belief states** $b_t = \text{RNN}(b_{t-1}, x_t)$
  - Enables **jumpy predictions** across arbitrary future time steps ( $t_1 < t_2$ ) without simulating intermediate states step-by-step
