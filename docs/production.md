# Production benchmark

The benchmark uses the model and text revisions in [the loader record](../results/unit1_loader_verification.json). The CUDA run used the NVIDIA GeForce RTX 5050 Laptop GPU, PyTorch 2.16.0+cu132, CuPy 14.3.0 and llama.cpp build 13569 (commit `00c5b836c6a6e4ba8ce16d5f3c3632da7a8fc560`). The 13.5 runtime DLLs shipped with llama.cpp stay beside its binaries. PyTorch uses its own CUDA 13.2 runtime.

## Local files

- The project interpreter is `.venv/Scripts/python.exe`. The CUDA binaries are in `.venv/llama-b13569`.
- The converter, GGUF files, raw WikiText-2 input, llama.cpp logs and scoring cache are under `.venv/llama-src` and `.venv/benchmark`.
- The 30 sweep files and single fp16 floor are in `results/sweep`. The verifier compares each payload with the packed weights in `.venv/benchmark/weights` before recording its size and SHA-256 hash. [Search verification](../results/search_verification.json)

## Reproduction

Use a clean virtual environment and working directory to recompute the study. The saved score cache is keyed by bit-width assignment and assumes the fixed model revision, tokenizer, datasets, scoring window and compute settings in this run. Keep separate working directories for experiments that change any of those inputs.

Install the project dependencies as in the README, selecting the [CUDA PyTorch wheel](https://download.pytorch.org/whl/cu132/torch/) and adding `cupy-cuda13x==14.3.0`, `resvg-py==0.5.0`, `sentencepiece` and `protobuf`. Use the [llama.cpp b13569 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13569) and its matching source checkout. Convert the pinned checkpoint with `convert_hf_to_gguf.py --outtype bf16`. Join the WikiText-2 raw test rows with two line feeds in UTF-8. The resulting stream has 299,078 Qwen tokens.

In `.venv/benchmark`, use `reference.gguf` and `wiki.test.raw` as the input names. Repeat these commands for Q2_K, Q3_K_M, Q4_K_M and Q5_K_M, substituting the corresponding name in each argument. Capture standard output and standard error together in a UTF-8 log.

```text
llama-quantize reference.gguf Q2_K.gguf Q2_K 4
llama-perplexity -m Q2_K.gguf -f wiki.test.raw -c 512 -b 512 -ngl 99 -t 4 > Q2_K.ppl.log 2>&1
```

Run the following from the repository root with the virtual environment active. The first command measures the tied embedding and the first query projection with the standard runner. The check compares the CUDA implementation against that full projection. The production run also retained the original first key projection after checking agreement.

```bash
python -m scripts.run_unit3_damage --device cuda --batch-size 2 --checkpoint-every 1 --max-units 2
python -m scripts.run_cuda_study check
python -m scripts.run_cuda_study calibrate
python -m scripts.run_cuda_study plan
python -m scripts.run_cuda_study score
python -m scripts.verify_production_search
python -m scripts.production_report
```

Each decoder measurement reuses the reference input to the first affected block and replays the entire remaining network. Joint scoring caches reference hidden states and uses the complete vocabulary. A CUDA kernel computes fp32 log-softmax, KL and next-token loss. One file can serve multiple budgets if every bit-width matches. All 843 packed weight choices and decoded GPU inputs were checked against the standard quantizer. Norms and biases account for 143,104 additional bytes.

The solver uses a byte price to exclude widths whose lower bound exceeds a feasible score. Equal-byte upgrades favor larger reductions in damage. CBC solves the remaining integer program. The independent verifier represents the measured scores as exact binary fractions and enumerates any alternatives that could match or improve each solution, including the byte and model-order tie-breaks.
