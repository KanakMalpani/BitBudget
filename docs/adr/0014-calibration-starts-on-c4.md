# Calibration starts as 128 C4 sequences of 512 tokens

The first tables use 128 sequences of 512 tokens from C4 English, shuffled with seed 0. Damage is measured on WikiText-2 test. The pair can be replaced if a better one shows up. Unit damage and layer-output error stay on calibration text either way, and Damage stays on held-out text.

## Considered options

- Calibrate on WikiText-2 train and score Damage on WikiText-2 test. One corpus, and the Allocation can look good by learning the articles it is graded on.
