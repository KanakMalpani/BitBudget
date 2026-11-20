# A uniform Allocation leaves leftover bytes unspent

A uniform Allocation gives every decoder Unit one shared bit-width. The Embedding may still be 4, 8, or 16. If the next shared width does not fit in the Budget, those bytes stay unspent, and the chart labels them. Mixed precision is then compared at the same Budget, where it can spend bytes that uniform cannot. The label stops a reader from treating the unspent bytes as a hidden penalty.

## Considered options

- Spend the leftover by raising the Embedding only. That uses the Budget, and it makes the uniform point depend on an embedding choice the decoder comparison was not about.
- Call a partial upgrade uniform, with some decoder Units one rung higher. That spends the Budget by becoming a mixed Allocation.
