# Flow-based Generative Models

$$\log p(\mathbf{x}) = \log \pi_0(\mathbf{z}_0) - \sum_{i=1}^K \log\left\vert\det\dfrac{d f_i}{d\mathbf{z}_{i-1}}\right\vert$$

- Generative framework that explicitly learns the true probability density function of data $p(\mathbf{x})$ (unlike GANs and VAEs)
- **Core mechanism (Normalizing Flows)**: transforms a simple base distribution $\pi_0(\mathbf{z}_0)$ (e.g., Gaussian) into a complex data distribution $p(\mathbf{x})$ via a sequence of $K$ invertible transformations $\mathbf{x} = f_K \circ \dots \circ f_1(\mathbf{z}_0)$
- Relies on the **change of variables theorem** to track density changes through each step using the Jacobian determinant
- Trained directly by minimizing the exact **negative log-likelihood (NLL)** of the training data
- **Key architectural requirements** for each transformation $f_i$:
  - **Easily invertible**: allows mapping in both directions (data generation $\mathbf{z} \to \mathbf{x}$ and density estimation/inference $\mathbf{x} \to \mathbf{z}$)
  - **Tractable Jacobian determinant**: keeps likelihood computation efficient during backpropagation (e.g., via triangular Jacobians in coupling layers like RealNVP/Glow or autoregressive flows like MAF/IAF)
- **Main limitations**:
  - **Architectural constraints**: restricting layers to be invertible with fast Jacobian determinants limits model expressiveness compared to unconstrained networks
  - **Dimensionality preservation**: latent space $\mathbf{z}$ must have the exact same dimensionality as the input $\mathbf{x}$ (no bottleneck compression), making high-resolution modeling memory-intensive

---

**Reference:** [Flow-based Deep Generative Models — Lil'Log](https://github.io)
