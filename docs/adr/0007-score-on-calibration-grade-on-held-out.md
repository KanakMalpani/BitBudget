# Unit scores use calibration text and Damage uses held-out text

Unit damage and layer-output error are computed on calibration text. Damage is computed on held-out text, which the search never sees. About 50 random Allocations are scored on both, and both rank correlations are published. A sum that tracks loss on calibration text and fails on held-out text is a result, not a number to drop.

## Considered options

- Score Unit damage on the same held-out text used for Damage. A cleaner additivity test on one distribution, and it tunes the search on the text it is graded on.
- Publish only the correlation that looks good. Smaller story, and it hides a domain-shift failure.
