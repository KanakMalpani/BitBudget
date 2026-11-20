# The sweep runs from the 2-bit file to the 8-bit file

The sweep is ten Budgets, evenly spaced in whole-file bytes, from the file with every decoder Unit at 2 bits and the Embedding at 4 bits, up to the file with every decoder Unit at 8 bits and the Embedding at 8 bits. The endpoints are those two files, header included, not their payloads. The all-16-bit file is one reference point outside the sweep. The claim about mixed precision is in this band. Extending the sweep through 16 bits spends measurement on a region where the Allocation has little to decide.

## Considered options

- Space the ten Budgets from the 2-bit file through the 16-bit file. A complete curve, with most of the points past the band where allocation matters.
