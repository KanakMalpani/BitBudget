# This version quantizes by round-to-nearest

Every bit-width in this version is round-to-nearest: fp16 at 16 bits, group-128 asymmetric 8-bit, 4-bit, and 2-bit (an fp16 scale and an fp16 zero per group), and sign times per-group mean-absolute-value at 1 bit. A gain over uniform round-to-nearest is then a gain from the Allocation alone. Reconstruction, which sets the discrete weights to reduce layer-output error, is the next version. Its numbers stay off this version's curves.

## Considered options

- GPTQ inside the search at 2 and 4 bits. A stronger quantizer, and it would mix "where the bits went" with "how the weights were rounded" in the same number.
