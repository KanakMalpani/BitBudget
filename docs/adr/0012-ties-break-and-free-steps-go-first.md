# Ties break toward the smaller file, and a free step is taken first

If two Allocations have the same sum of Unit damages, the exact search keeps the smaller file, then the earlier assignment in the order from `spec.units()`. That list is layer by layer, so layer 2 comes before layer 10. An alphabetical sort of the unit names would do the opposite. The same inputs then produce the same Allocation. Greedy takes a lower bit-width whose Unit damage is less than or equal to the current one before it takes any step that increases Unit damage. A noisy calibration score can otherwise make a cheaper rung look like a step to avoid.

## Considered options

- Break ties by alphabetical unit name. Also deterministic, and layer 10 sorts before layer 2.
- Break ties by unit name before file size. Also deterministic, and it can keep a larger file when a smaller one has the same score.
- Treat a zero or negative change in Unit damage like any other ratio. That can skip a rung that does not cost Damage.
