# k-quants are compared on perplexity, not on Damage

llama.cpp k-quants (Q2_K, Q3_K_M, Q4_K_M, Q5_K_M) appear on a perplexity-versus-file-size curve. Our WikiText-2 perplexity uses the context length of the pinned llama.cpp run, and Damage is computed on those same chunks at that same context length. They do not appear on the Damage curve. Damage needs a next-token distribution, and a k-quant file does not give us one we can treat as ours.

## Considered options

- Estimate a KL for k-quants from their perplexity. One shared y-axis, and it would invent a number the file does not contain.
- Drop k-quants until a shared KL exists. A single curve, and it removes the practical baseline readers will ask for.
