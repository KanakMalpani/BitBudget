# The sweep runs from the 2-bit file to the 8-bit file

The sweep is ten Budgets, evenly spaced in bytes, from every decoder Unit at 2 bits with the Embedding at 4 bits, up to every decoder Unit at 8 bits with the Embedding at 8 bits. The all-16-bit file is one reference point outside the sweep. The claim about mixed precision is in this band. Extending the sweep through 16 bits spends measurement on a region where the Allocation has little to decide.

## Considered options

- Space the ten Budgets from the 2-bit file through the 16-bit file. A complete curve, with most of the points past the band where allocation matters.
