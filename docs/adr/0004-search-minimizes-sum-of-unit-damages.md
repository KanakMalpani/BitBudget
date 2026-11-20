# The search minimizes the sum of Unit damages

The search scores an Allocation as the sum of its Unit damages and keeps the Allocation with the lowest sum that fits the Budget. The Pareto curve plots real Damage of that whole Allocation, measured after the search. The sum is what makes an exact solver possible. It is wrong when quantizing one Unit changes the inputs of a later Unit, so two mild Units can be severe together. v1 measures that disagreement and publishes it. A search that scores real Damage directly is justified only when the sum ranks Allocations badly.

## Considered options

- Score real Damage inside the search. That sees interactions between Units, and it costs a forward pass per candidate, so it cannot drive a budget sweep until the sum has been shown to rank badly.
- Minimize the Proxy (layer-output error). Cheaper than Unit damage, and it would make the Proxy the definition of success instead of something we test against Damage.
