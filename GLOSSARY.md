# Mixed-precision allocation

Bit-widths for the weight matrices of a small language model, chosen so a fixed serialized size is met.

## Model

**Reference**:
The released Qwen2.5-0.5B-Instruct checkpoint, in bfloat16. Damage is the divergence from its next-token distribution.
_Avoid_: teacher, baseline, original

**Unit**:
One weight matrix that receives a single bit-width. In a decoder block the Units are the query, key, value, output, gate, up, and down projections.
_Avoid_: layer, block, module

**Embedding**:
The tied token embedding and output projection, counted as one Unit.
_Avoid_: lm_head (as a Unit of its own)

**Bit-width**:
The precision assigned to a Unit. A decoder Unit is 1, 2, 4, 8, or 16 bits. The Embedding is 4, 8, or 16 bits.
_Avoid_: dtype, precision mode

**Allocation**:
One bit-width for every Unit.
_Avoid_: config, scheme, policy

**Budget**:
The byte size of the whole serialized file, including the 8-byte prefix and the header.
_Avoid_: average bits, bit budget, payload, memory limit

**Payload**:
The packed weights, scales, zeros, norms, and biases inside the file. The Budget is the payload plus the 8-byte prefix and the header.
_Avoid_: file size, budget

**Uniform**:
An Allocation in which every decoder Unit has the same bit-width. The Embedding may be 4, 8, or 16. Any bytes of the Budget that the next shared width does not fit are unspent.
_Avoid_: baseline, equal bits

**Unspent bytes**:
The part of a Budget that a uniform Allocation does not use.
_Avoid_: padding, slack

**Exact allocation**:
The feasible Allocation with the smallest sum of Unit damages under a Budget. If two Allocations tie, the smaller file wins, then the earlier assignment in the order from `spec.units()`, which lists layer 2 before layer 10.
_Avoid_: ILP solution, optimum

**Greedy allocation**:
The Allocation made by starting at every Unit's maximum bit-width and lowering one Unit to its next lower allowed bit-width at a time, until the Budget is met. A step that does not increase Unit damage is taken first. Any other step is the one with the smallest increase in Unit damage per byte saved.
_Avoid_: heuristic

**Greedy gap**:
The amount by which a greedy Allocation's summed Unit damage exceeds the exact Allocation's at the same Budget.
_Avoid_: regret, suboptimality

## Measurement

**Calibration text**:
Text used to score Units before an Allocation is chosen. Damage is never measured on it.
_Avoid_: training set

**Held-out text**:
Text used to measure Damage that was not used to choose the Allocation.
_Avoid_: test set, eval set

**Unit damage**:
Mean per-token KL from the Reference, on calibration text, when one Unit is quantized and every other Unit stays at Reference precision.
_Avoid_: sensitivity, single-layer loss

**Damage**:
Mean per-token KL from the Reference's next-token distribution to an Allocation's, on held-out text.
_Avoid_: perplexity, quality, error, loss

**Floor**:
The Damage of the Allocation that stores every weight in fp16.
_Avoid_: zero, baseline

**Layer-output error**:
The sum, over calibration tokens, of the squared difference between a Unit's Reference outputs and its round-to-nearest outputs. The inputs are the Reference's. This is the Proxy.
_Avoid_: Hessian, Fisher, reconstruction error

**Proxy**:
Layer-output error used in place of Unit damage. It is not what the search minimizes, and it is not Damage.
_Avoid_: sensitivity, omega, metric

## Quantizing

**Round-to-nearest**:
Replacing each weight with the closest value on the grid for its bit-width.
_Avoid_: truncation, naive quantization

**Reconstruction**:
Choosing the discrete weights inside a bit-width so that Unit's layer-output error on calibration activations gets smaller.
_Avoid_: rounding, fine-tuning, distillation
