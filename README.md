# BitBudget

[![BitBudget. Mixed-precision quantization for Qwen2.5-0.5B-Instruct. The heatmap shows the 397.38 MB exact allocation across 24 decoder layers.](docs/readme-cover.png)](results/REPORT.md)

**Choose a bit-width for each weight matrix under a whole-file byte limit.** BitBudget compares exact search, greedy search, and uniform round-to-nearest quantization on Qwen2.5-0.5B-Instruct.

[Benchmark report](results/REPORT.md) · [Standalone HTML](results/REPORT.html) · [Reproduce the run](docs/production.md) · [Verification record](results/search_verification.json) · [GitHub](https://github.com/KanakMalpani/BitBudget)

## What the benchmark found

Exact allocation achieved lower held-out KL than uniform at **9 of 10 budgets** and lower than greedy at **7 of 10**. Uniform 8-bit had the lowest perplexity in the sweep, **15.1997** at **509.62 MB**.

### A closer look at the 397.47 MB budget

| Allocation | File size | Held-out KL ↓ | Perplexity ↓ |
| --- | ---: | ---: | ---: |
| Exact | 397.38 MB | **0.05884** | **15.9099** |
| Greedy | 397.19 MB | 0.05990 | 15.9488 |
| Uniform 4-bit | 262.64 MB | 0.28523 | 19.7046 |

Uniform leaves the remaining bytes unused when the next shared bit-width exceeds the budget. At a similar file size, llama.cpp Q4_K_M measured **15.6539** perplexity at **397.81 MB**.

[![Held-out KL versus serialized file size for exact, greedy, uniform, and fp16 allocations.](results/damage_pareto.png)](results/REPORT.md#damage-pareto)

The study uses **128 C4 calibration sequences** and **148,920 held-out WikiText-2 predictions**. The solver minimizes summed calibration KL. Across 50 random allocations, that sum had a held-out Spearman correlation of **0.603**. The report includes direct whole-model measurements for every sweep point. Task accuracy remains unevaluated.

## What fits in the file

The file includes packed weights, quantization scales, zero points, norms, biases, and a header. The **168 decoder matrices** and **one tied embedding** have independently selectable widths. The output projection shares the embedding.

| Reference point | Payload bytes | Whole-file bytes |
| --- | ---: | ---: |
| Sweep start · 2-bit decoder, 4-bit embedding | 173,103,360 | 173,179,536 |
| Sweep end · uniform 8-bit | 509,540,608 | 509,616,833 |
| fp16 floor | 988,065,536 | 988,099,859 |

The 2-, 4-, and 8-bit formats use groups of 128 input weights with one fp16 scale and one fp16 zero point per group. The 1-bit format stores the sign and encodes zero with the positive sign. Norms and the query, key, and value biases stay bfloat16.

## Run it

Use Python 3.12 in a virtual environment.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Five tests load the pinned model and datasets. Use `python -m pytest -m "not live"` for a run without those downloads.

<details>
<summary>Run the study from the command line</summary>

Run from the repository root. The first three commands select CUDA when available. Allow about 12 GB for the 31 BitBudget files, plus space for model and dataset caches.

```bash
python -m scripts.run_unit3_damage --batch-size 1
python -m scripts.run_unit5_additivity --batch-size 1 --perplexity
python -m scripts.run_unit6_sweep --batch-size 1
python -m scripts.run_baselines
python -m scripts.generate_report
```

For a short first run, pass `--max-units 1` to the damage command. Remove the limit to resume. The additivity check and sweep require a complete damage table. Pass `--max-points 1` for a short sweep.

To measure k-quants, put `llama-quantize` and `llama-perplexity` on PATH and pass `--gguf path/to/reference.gguf --wikitext path/to/wiki.test.raw` to the baseline command. See the pinned GPU setup and exact verification steps in the [production instructions](docs/production.md).

</details>

## Explore the results

| Artifact | What it contains |
| --- | --- |
| [Sweep data](results/sweep.json) | Exact, greedy, and uniform results at ten budgets, plus the fp16 floor |
| [Bit-width heatmap](results/heatmap.png) | All 30 sweep allocations across 169 units |
| [Damage table](results/tables.json) | KL and layer-output error for all 843 allowed unit and width combinations |
| [Additivity results](results/additivity.json) | Predicted and measured KL for 50 random allocations |
| [Baseline data](results/baselines.json) | Five uniform allocations and four llama.cpp k-quants |

[Glossary](GLOSSARY.md) · [Design decisions](docs/adr)
