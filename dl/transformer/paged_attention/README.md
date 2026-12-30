# vLLM & PagedAttention

KV Cache memory management: splitting K and V tensors into non-contiguous blocks (pages)

- High-throughput and memory-efficient inference engine and attention algorithm for LLMs
- We want to serve LLMs with larger batch sizes and longer context lengths to maximize GPU utilization and throughput
- Default serving systems pre-allocate a single contiguous chunk of GPU memory (HBM) for the maximum possible sequence length of each request, causing severe internal/external fragmentation and preventing memory sharing (up to 60–80% of KV cache memory is wasted)
- Solution:
  - **Paging (PagedAttention)**: inspired by OS virtual memory, it partitions the KV cache of each sequence into fixed-size blocks (pages) that can be stored in non-contiguous physical memory spaces. A block table maps logical KV blocks to physical blocks on the fly during attention computation
  - **Memory Sharing & Copy-on-Write**: allows different sequences (e.g., in parallel sampling, beam search, or shared system prompts) to share the same physical KV blocks, allocating a new block only when a token modifies the shared state
- Eliminates external fragmentation and reduces memory waste to under 4%, enabling significantly larger batch sizes and up to 2–4x higher serving throughput without changing model weights

[Explanation](https://www.youtube.com/watch?v=5ZlavKF_98U)
