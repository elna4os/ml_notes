# Flash attention

Attention: O = softmax(mask(QK^T/√d_k))\*V

- Fast and memory-efficient attention (hardware) implementation for transformers
- We want to train transformers on longer sequences, which is important for many applications such NLP, CV, etc. (long documents processing, high-resolution images, videos and so on)
- Default implementation does a lot of R/W operations between SRAM and HBM (GPU cores are idle while waiting for data)
- Solution:
  - **Tiling**: compute attention in tiles by sending to SRAM only the data needed for the current tile (queries, keys, values). Softmax for each new tile is computed using special online version of the algorithm. SRAM memory stores only special accumulators needed to compute softmax and the final output chunks
  - **Recomputation**: recompute intermediate values (attention tiles and softmax) during the backward pass
- Unlike default implementation, it has O(N^2) time complexity and O(N) memory complexity (no need to store full attention matrix in HBM)

[Explanation](https://www.youtube.com/watch?v=gMOAud7hZg4) from one of the authors of the paper.
