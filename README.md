# MPQ

![Payload bytes for the 2-bit, 8-bit, and fp16 files](docs/readme-banner.svg)

Pick a bit-width for every Linear. The budget is the file you can count by opening it.

Qwen2.5-0.5B-Instruct. **168** decoder Linears. One tied embedding. No second output matrix. **494,032,768** parameters.

## Three files

| File | What is stored | Payload |
| --- | --- | ---: |
| 2-bit end | decoder at 2 bits, embedding at 4 | 173,103,360 |
| 8-bit | every weight at 8 bits | 509,540,608 |
| fp16 floor | two bytes per parameter | 988,065,536 |

8-bit, 4-bit, and 2-bit share one rule: a group of **128** along the input, then an fp16 scale and an fp16 zero. On the full model those scales and zeros are **15,436,288** bytes. Norms and the query, key, and value biases stay bfloat16: **143,104** bytes.

The Budget is the whole file. Add an 8-byte prefix and a JSON header to the payload above.

## The ladder

| Bits | Codes | Stored beside the codes |
| --- | --- | --- |
| 16 | fp16 | nothing |
| 8, 4, 2 | round-to-nearest inside each group of 128 | fp16 scale and fp16 zero |
| 1 | sign | fp16 mean absolute value per group |

A zero weight at 1 bit takes the positive sign. One bit cannot store a third state. The embedding may be 4, 8, or 16. A decoder Unit may be 1.

Each square row in the banner is that width against fp16: 2 of 16, 8 of 16, 16 of 16.

## Run

```bash
python -m pytest
```

Seventeen tests. Twelve functions, and one of them runs once per bit-width.

## This slice

Units, the byte formula, round-to-nearest, and a writer whose length matches the formula.

Search, Damage, and Reconstruction are decided and not built yet. The words are in [GLOSSARY.md](GLOSSARY.md). The reasons are in [docs/adr](docs/adr).
