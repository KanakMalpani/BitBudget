# The budget is serialized bytes of the whole model

The search constraint and the Pareto x-axis are the byte size of the whole serialized file: the header, packed weights, scales, zeros, the Embedding, norms, and biases. The payload alone is not the Budget. The header changes with the Allocation, because a 16-bit file lists no scales or zeros and a grouped file lists both. On Qwen2.5-0.5B that header, with its 8-byte prefix, is 76,176 bytes at the 2-bit end, 76,225 bytes at 8-bit, and 34,323 bytes at fp16. Average bits per weight stay a label on that file.

## Considered options

- Average bits per decoder weight. Easy to line up with papers, and it ignores scales and the Embedding.
- Peak runtime memory. That needs a real allocator and kernels, which this version does not measure.
