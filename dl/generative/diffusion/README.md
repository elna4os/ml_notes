# Diffusion Models

$$L = \mathbb{E}_{t, x_0, \epsilon}\Big[\|\epsilon - \epsilon_\theta(\sqrt{\bar{\alpha}_t}x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon, t)\|^2\Big]$$

- **Formula breakdown**:
  - $x_0$: original clean data sample from the training set
  - $t$: randomly sampled diffusion timestep from $1$ to $T$
  - $\epsilon$: random Gaussian noise added to the clean data
  - $\bar{\alpha}_t$: cumulative noise schedule factor controlling how much original signal remains at step $t$ (so $\sqrt{\bar{\alpha}_t}x_0 + \sqrt{1 - \bar{\alpha}_t}\epsilon$ constructs the noisy sample $x_t$ in one closed-form step)
  - $\epsilon_\theta(x_t, t)$: neural network trained to predict the exact noise component $\epsilon$ present in $x_t$
- **Core idea**: generates new samples by learning to gradually remove Gaussian noise from pure random noise
- **Forward pass**: corrupts data over $T$ Markov steps by slowly adding Gaussian noise until only unstructured noise remains
- **Reverse pass**: uses a denoising network (typically U-Net or Transformer) to reverse each step and recover clean data
- **Key strengths**:
  - Produces sharp, diverse samples without unstable adversarial training
  - Supports flexible conditioning (e.g., classifier-free guidance)
- **Main limitations**:
  - **Slow generation**: requires many sequential denoising steps at inference (addressed by DDIM, distillation, or latent-space diffusion)

---

**Reference:** [Diffusion Models — Lil'Log](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
