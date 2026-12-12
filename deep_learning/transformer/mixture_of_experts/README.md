# Mixture of Experts (MoE)

MoE layer: $y = \sum_{i \in \text{Top-}k} G(x)_i \cdot E_i(x)$, where $G(x) = \text{Softmax}(\text{Top-}k(x \cdot W_g))$

- **Core Idea**: decouples model capacity (total parameters / stored knowledge) from compute cost (FLOPs per token) via conditional computation
- **Evolution**:
  - _1991 (Jacobs et al.)_: introduced for task decomposition ("divide and conquer") across small sub-networks. All experts were evaluated for every input (no FLOP savings)
  - _2017 (Shazeer et al.)_: adapted as **Sparsely-Gated MoE** (initially between LSTM layers) to scale models to billions of parameters while keeping per-token compute constant
  - _Modern LLMs_: widely used in Transformers by replacing dense Feed-Forward Networks (FFN)
- **Problem with Dense Models**: scaling laws show that larger models perform better, but in dense Transformers every token activates 100% of parameters, making training and inference prohibitively expensive
- **How Sparse MoE Works**:
  - **FFN Replacement**: a single large FFN layer is replaced with $N$ independent, smaller FFN blocks ("experts") $E_1, \dots, E_N$
  - **Gating / Routing**: a lightweight linear layer $W_g$ computes logits for all $N$ experts per token and selects only the **Top-$k$** (usually $k=1$ or $k=2$). Inactive experts are skipped completely
  - **Weighted Sum**: Softmax is applied to the Top-$k$ logits to get gating probabilities. This happens **both during training and inference** to weight and scale the active experts' outputs before summing them
- **Training Challenge (Routing Collapse)**:
  - Without constraints, the router tends to favor a few "popular" experts, leaving others undertrained
  - **Solution**: add an **Auxiliary Load Balancing Loss** (Switch Transformer formulation) to penalize uneven token distribution:
    $$\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i$$
    where $N$ is the number of experts, $\alpha$ is a hyperparameter, $f_i$ is the fraction of tokens dispatched to expert $i$, and $P_i$ is the average router probability allocated to expert $i$ across the batch (minimized when $f_i = P_i = \frac{1}{N}$)
- **Key Trade-off & Example**:
  - **Compute vs. Memory**: drastically reduces FLOPs per token, **but still requires massive VRAM** because all $N$ experts must reside in GPU memory (any expert might be needed for the next token)
  - _Example (Mixtral 8x7B)_: has **47B** total parameters (8 experts per layer, shared Attention), but activates only **~13B** parameters ($k=2$) per token — matching the speed of a 13B dense model with the knowledge capacity of a much larger one
