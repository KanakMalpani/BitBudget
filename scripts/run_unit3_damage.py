"""Measure per-unit KL damage and the layer-output proxy on C4.

The Reference stays in fp32. Forwards on a GPU use bf16 only when the device
supports it (Ampere and newer). A T4 or P100 uses fp16. KL is reduced in
fp32. Re-running the same command resumes from ``results/tables.json``.
"""

import argparse
from pathlib import Path

import torch

from bitbudget.damage import inference_dtype, measure_damage_tables
from bitbudget.load import load_calibration, load_reference, load_tokenizer
from bitbudget.spec import QWEN_0_5B


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unit 3: per-unit KL damage and the layer-output proxy.")
    parser.add_argument("--output", type=Path, default=Path("results/tables.json"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=7)
    parser.add_argument("--max-units", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    if args.fresh and args.output.is_file():
        args.output.unlink()
    device = _device(args.device)
    tokenizer = load_tokenizer()
    calibration = load_calibration(tokenizer)
    model = load_reference().to(device=device, dtype=torch.float32)
    input_ids = torch.from_numpy(calibration.input_ids)
    print(f"compute dtype {inference_dtype(device)} on {device}", flush=True)
    document = measure_damage_tables(
        model,
        QWEN_0_5B,
        input_ids,
        batch_size=args.batch_size,
        device=device,
        checkpoint_path=args.output,
        checkpoint_every=args.checkpoint_every,
        stop_after=args.max_units,
    )
    print(f"wrote {args.output} complete={document['complete']} units={len(document['units'])}", flush=True)


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


if __name__ == "__main__":
    main()
