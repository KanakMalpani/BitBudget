# 1-bit stays in the search at every Budget

Decoder Units may be 1, 2, 4, 8, or 16 bits, including at the small end of the sweep, where the Budget equals an all-2-bit decoder plus a 4-bit Embedding. A 1-bit Unit frees bytes that another Unit can spend. The additivity check draws five Allocations at each Budget from that same set. Each draw picks a decoder bit-width uniformly from {1, 2, 4, 8, 16} and an Embedding width uniformly from {4, 8, 16}. While the file is over the Budget, a random Unit is lowered one step. The repair ignores Unit damage. A draw that cannot fit even at the minimum widths is discarded and redrawn.

## Considered options

- Remove 1-bit from the draws because the sweep's smallest file is 2-bit. That would sample a smaller space than the search and leave the 1-bit hypothesis unchecked.
