# Damage is held-out token KL against the Reference

Damage is the token-level KL from the Reference to the Allocation on text that was not used to choose the Allocation. Nearby Allocations at mild compression barely move perplexity, so perplexity is a poor ranking signal for the search. Perplexity and task accuracy are still reported beside Damage. They are not the quantity the search minimizes.

## Considered options

- WikiText-2 perplexity as the objective. Comparable with published numbers, and blunt when Allocations are close.
- Task accuracy as the objective. High variance on a 0.5B model, and too expensive to evaluate inside the search.
