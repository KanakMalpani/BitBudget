# Qwen2.5-0.5B-Instruct allocation benchmark

Exact allocation achieved lower held-out KL than uniform allocation at 9 of 10 budgets and lower KL than greedy allocation at 7 of 10. The lowest perplexity in the sweep was 15.1997 for the 509.62 MB uniform file.

At similar file sizes, llama.cpp Q4_K_M measured 15.6539 perplexity at 397.81 MB. The closest exact allocation measured 15.9099 at 397.38 MB.

Across the 50 random allocations, summed unit KL had a held-out Spearman correlation of 0.603 and a mean absolute error of 3.016 nats per token. The solver minimizes the calibration sum. Use the direct held-out measurements to compare files.

The sweep used 584 complete WikiText-2 test chunks with 255 predictions each. The independent check verified all ten optima and recorded hashes for 31 files. This run covers held-out KL and WikiText-2 perplexity. Task accuracy remains unevaluated.

[Standalone report](REPORT.html) · [Run details](../docs/production.md) · [Verification record](search_verification.json)

The chart plots WikiText-2 perplexity against the Budget, the byte length of the whole serialized file. Damage is held-out token KL from the Reference and is listed beside perplexity. llama.cpp k-quants are on the perplexity chart only.

## Pareto

![Perplexity versus whole-file bytes](pareto.svg)

| method | series | file_nbytes | WikiText-2 perplexity | Damage | frontier |
| --- | --- | ---: | ---: | ---: | --- |
| uniform_rtn_1_4 | uniform | 122839414 | 17506483.989783 | n/a | yes |
| greedy | greedy | 172363492 | 8002.013991 | 6.304424 | yes |
| exact | exact | 173162725 | 6744.834711 | 6.125129 | yes |
| uniform | uniform | 173179536 | 598537.797316 | 10.651822 |  |
| greedy | greedy | 210232041 | 335.854588 | 3.090434 | yes |
| exact | exact | 210542186 | 233.787899 | 2.754763 | yes |
| greedy | greedy | 247912625 | 25.750234 | 0.572277 | yes |
| exact | exact | 247941298 | 26.804134 | 0.600593 |  |
| uniform | uniform | 262636176 | 19.704575 | 0.285228 | yes |
| greedy | greedy | 285168122 | 17.813943 | 0.177620 | yes |
| exact | exact | 285278976 | 17.814578 | 0.177644 |  |
| greedy | greedy | 306893832 | 17.216576 | 0.142768 | yes |
| exact | exact | 322667264 | 17.055913 | 0.128971 | yes |
| llama_cpp_Q2_K | kquant | 338612800 | 19.064100 | n/a |  |
| llama_cpp_Q3_K_M | kquant | 355471936 | 16.658600 | n/a | yes |
| exact | exact | 360051721 | 16.453691 | 0.097015 | yes |
| greedy | greedy | 397185296 | 15.948846 | 0.059902 | yes |
| exact | exact | 397382665 | 15.909892 | 0.058842 | yes |
| llama_cpp_Q4_K_M | kquant | 397813312 | 15.653900 | n/a | yes |
| llama_cpp_Q5_K_M | kquant | 420091456 | 15.663400 | n/a |  |
| greedy | greedy | 434790963 | 15.795365 | 0.038981 |  |
| exact | exact | 434834967 | 15.733608 | 0.036976 |  |
| greedy | greedy | 470568284 | 15.498989 | 0.021843 | yes |
| exact | exact | 472123240 | 15.493266 | 0.021823 | yes |
| greedy | greedy | 507601830 | 15.291924 | 0.010600 | yes |
| exact | exact | 509532855 | 15.295913 | 0.010781 |  |
| uniform | uniform | 509616833 | 15.199684 | 0.001861 | yes |
| uniform_rtn_16_16 | floor | 988099859 | 15.207390 | 0.000671 |  |

The fp16 floor is `uniform_rtn_16_16` at 988099859 bytes, WikiText-2 perplexity 15.207390, Damage 0.000671.

## Damage Pareto

Damage is held-out token KL from the Reference, plotted against the same whole-file bytes. llama.cpp k-quants are left off this curve.

![Held-out KL versus whole-file bytes](damage_pareto.svg)

| method | series | file_nbytes | Damage | frontier |
| --- | --- | ---: | ---: | --- |
| greedy | greedy | 172363492 | 6.304424 | yes |
| exact | exact | 173162725 | 6.125129 | yes |
| uniform | uniform | 173179536 | 10.651822 |  |
| greedy | greedy | 210232041 | 3.090434 | yes |
| exact | exact | 210542186 | 2.754763 | yes |
| greedy | greedy | 247912625 | 0.572277 | yes |
| exact | exact | 247941298 | 0.600593 |  |
| uniform | uniform | 262636176 | 0.285228 | yes |
| greedy | greedy | 285168122 | 0.177620 | yes |
| exact | exact | 285278976 | 0.177644 |  |
| greedy | greedy | 306893832 | 0.142768 | yes |
| exact | exact | 322667264 | 0.128971 | yes |
| exact | exact | 360051721 | 0.097015 | yes |
| greedy | greedy | 397185296 | 0.059902 | yes |
| exact | exact | 397382665 | 0.058842 | yes |
| greedy | greedy | 434790963 | 0.038981 | yes |
| exact | exact | 434834967 | 0.036976 | yes |
| greedy | greedy | 470568284 | 0.021843 | yes |
| exact | exact | 472123240 | 0.021823 | yes |
| greedy | greedy | 507601830 | 0.010600 | yes |
| exact | exact | 509532855 | 0.010781 |  |
| uniform | uniform | 509616833 | 0.001861 | yes |
| uniform_rtn_16_16 | floor | 988099859 | 0.000671 | yes |

Greedy gap is the exact Allocation's summed Unit damage subtracted from the greedy sum.
- Budget 173179536: greedy 2.778094 minus exact 2.725975 is 0.052119.
- Budget 210561458: greedy 1.440534 minus exact 1.419011 is 0.021523.
- Budget 247943380: greedy 0.611781 minus exact 0.611224 is 0.000556.
- Budget 285325302: greedy 0.247480 minus exact 0.247198 is 0.000282.
- Budget 322707224: greedy 0.215858 minus exact 0.201377 is 0.014482.
- Budget 360089145: greedy 0.215858 minus exact 0.166216 is 0.049643.
- Budget 397471067: greedy 0.129939 minus exact 0.129447 is 0.000492.
- Budget 434852989: greedy 0.104540 minus exact 0.104497 is 0.000042.
- Budget 472234911: greedy 0.085641 minus exact 0.084930 is 0.000711.
- Budget 509616833: greedy 0.069717 minus exact 0.069083 is 0.000633.

## Additivity

Predicted sum of Unit damages against measured joint KL. Pearson and Spearman correlations are reported for calibration text and for held-out text.

| split | n | KL Pearson | KL Spearman | PPL Pearson | PPL Spearman |
| --- | ---: | ---: | ---: | ---: | ---: |
| calibration | 50 | 0.669035 | 0.615750 | n/a | n/a |
| held-out | 50 | 0.644262 | 0.602977 | 0.460369 | 0.610660 |

![Predicted and measured joint KL](additivity.svg)

## Heatmap

Each cell is the bit-width of one decoder Unit. The Embedding is its own row. Panels are the Allocations that named a Budget.

Methods: exact, greedy, uniform. Budgets: 173179536, 210561458, 247943380, 285325302, 322707224, 360089145, 397471067, 434852989, 472234911, 509616833. These are the ten Budgets from the 2-bit file to the 8-bit file.

[Open the full-size bit-width heatmap](heatmap.svg)

## Unit damage

Unit damage is the mean per-token KL on calibration text with one Unit quantized. Layer-output error is the Proxy. It is not Damage.

The largest Unit damage is 2.927702 at 1 bit on `model.layers.2.mlp.down_proj.weight`.

## Uniform bytes left unspent

A uniform Allocation leaves bytes unspent when the next shared width does not fit the Budget.

| method | budget | file_nbytes | unspent_bytes |
| --- | ---: | ---: | ---: |
| uniform | 173179536 | 173179536 | 0 |
| uniform | 210561458 | 173179536 | 37381922 |
| uniform | 247943380 | 173179536 | 74763844 |
| uniform | 285325302 | 262636176 | 22689126 |
| uniform | 322707224 | 262636176 | 60071048 |
| uniform | 360089145 | 262636176 | 97452969 |
| uniform | 397471067 | 262636176 | 134834891 |
| uniform | 434852989 | 262636176 | 172216813 |
| uniform | 472234911 | 262636176 | 209598735 |
| uniform | 509616833 | 509616833 | 0 |

## Inputs

Read: additivity.json, baselines.json, sweep.json, tables.json. Ignored: search_verification.json, unit1_loader_verification.json, unit2_apply_serialize_verification.json, unit4_search_solver_verification.json.
