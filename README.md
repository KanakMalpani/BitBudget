# MPQ

<p align="center">
  <img src="docs/readme-banner.svg" alt="Whole-file Budgets for the 2-bit, 8-bit, and fp16 files, above the 168 Linears" width="100%">
</p>

One bit-width for every Linear in Qwen2.5-0.5B-Instruct. The budget is the file.

The big numbers are the Budget, the whole file, drawn to scale. The smaller figure under each bar is the payload. The strip is the model: 24 layers, seven projections, 168 Linears, one cell each. It is the shape of the network, not a search result. The fp16 header is shorter because that file stores no scales or zeros.

| File | Payload | Budget |
| --- | ---: | ---: |
| 2-bit end. Decoder at 2, embedding at 4. | 173,103,360 | 173,179,536 |
| 8-bit. Every weight. | 509,540,608 | 509,616,833 |
| fp16 floor. Two bytes per parameter. | 988,065,536 | 988,099,859 |

8, 4, and 2 share a group of 128 along the input, plus an fp16 scale and an fp16 zero. Those scales and zeros are **15,436,288** bytes. Norms and the query, key, and value biases stay bfloat16: **143,104** bytes. **494,032,768** parameters. No second copy of the output matrix.

1-bit is a sign. A zero weight takes the positive sign.

```bash
pip install -e ".[dev]"
python -m pytest
```

Seventy-seven tests. Five download the released checkpoint, the first C4 English train shard, and WikiText-2 test. The words are in [GLOSSARY.md](GLOSSARY.md). The reasons are in [docs/adr](docs/adr).
