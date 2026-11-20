# The budget is serialized bytes of the whole model

The search constraint and the Pareto x-axis are the byte size of the serialized model: packed weights, scales, zeros, padding, the Embedding, norms, and biases. Average bits per weight stay a label on that file. A 4-bit group with a scale and a zero is larger than four bits times the weight count, and the Embedding is about 28% of Qwen2.5-0.5B's parameters, so a weight-only average would rank two files differently from their real size.

## Considered options

- Average bits per decoder weight. Easy to line up with papers, and it ignores scales and the Embedding.
- Peak runtime memory. That needs a real allocator and kernels, which this version does not measure.
