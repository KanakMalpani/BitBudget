# Allocate one bit-width per Linear

Each decoder Linear is its own Unit (168 on Qwen2.5-0.5B), and the tied embedding and output projection are one extra Unit. The study has to show which matrices are sensitive; one bit-width for a whole decoder block would hide a query projection that wants 8 bits beside a gate projection that tolerates 2. Coarser rules (one width per block, or one width for every value projection) can be added later as constraints. They do not change what a Unit is.

## Considered options

- One bit-width per decoder block (24 choices on 0.5B). Fewer measurements, and it erases differences inside the block.
- One bit-width per projection type, such as "every value projection is 4 bits." Closer to some hand-tuned schemes, and it cannot express "early layers high, later layers low."
