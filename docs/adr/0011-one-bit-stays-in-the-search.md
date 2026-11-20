# 1-bit stays in the search at every Budget

Decoder Units may be 1, 2, 4, 8, or 16 bits, including at the small end of the sweep, where the Budget equals an all-2-bit decoder plus a 4-bit Embedding. A 1-bit Unit frees bytes that another Unit can spend. The five random Allocations at each Budget are drawn from that same set, so the additivity check covers choices the search can make.

## Considered options

- Remove 1-bit from the draws because the sweep's smallest file is 2-bit. That would sample a smaller space than the search and leave the 1-bit hypothesis unchecked.
