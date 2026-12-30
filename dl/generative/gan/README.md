# Generative Adversarial Network (GAN)

$$\min_G \max_D L(D, G) = \mathbb{E}_{x \sim p_{r}(x)} [\log D(x)] + \mathbb{E}_{z \sim p_z(z)} [\log(1 - D(G(z)))]$$

- Game-theory-inspired generative framework for synthesizing realistic content (images, text, music)
- Consists of two neural networks competing in a zero-sum minimax game:
  - **Generator ($G$)**: produces synthetic samples from random noise $z$ to mimic the real data distribution $p_r$ and fool the discriminator
  - **Discriminator ($D$)**: acts as a critic, estimating the probability that a given sample comes from the real dataset rather than $G$
- When $D$ is optimal, minimizing the GAN loss corresponds to minimizing the Jensen–Shannon (JS) divergence between real and generated distributions ($p_r$ and $p_g$)
- **Main training challenges**:
  - **Unstable convergence**: concurrent gradient updates make it hard to achieve Nash equilibrium
  - **Vanishing gradients**: a near-perfect discriminator provides zero gradient to update the generator (due to disjoint low-dimensional supports)
  - **Mode collapse**: the generator gets stuck producing a narrow variety of identical outputs

[Explanation](https://lilianweng.github.io/posts/2017-08-20-gan/)
