"""Sweep ten Budgets from the 2-bit file to the 8-bit file, plus the fp16 floor.

Each Allocation is scored with calibration KL, held-out KL (Damage), and
WikiText-2 perplexity. Each finished Budget is checkpointed in
``results/sweep.json``. A second run skips Budgets already in that file.
MPQ1 files land in ``results/sweep``.
"""

import argparse
import json
from pathlib import Path

import torch

from bitbudget.load import load_calibration, load_held_out, load_reference, load_tokenizer
from bitbudget.spec import QWEN_0_5B
from bitbudget.sweep import run_sweep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unit 6: ten Budgets plus the fp16 floor.")
    parser.add_argument("--tables", type=Path, default=Path("results/tables.json"))
    parser.add_argument("--output", type=Path, default=Path("results/sweep.json"))
    parser.add_argument("--file-dir", type=Path, default=Path("results/sweep"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)
    if args.fresh and args.output.is_file():
        args.output.unlink()
    device = _device(args.device)
    tables = _read_tables(args.tables)
    tokenizer = load_tokenizer()
    calibration = load_calibration(tokenizer)
    held_out = load_held_out(tokenizer)
    model = load_reference().to(device=device, dtype=torch.float32)
    document = run_sweep(
        model,
        QWEN_0_5B,
        tables,
        torch.from_numpy(calibration.input_ids),
        torch.from_numpy(held_out.input_ids),
        output_path=args.output,
        file_dir=args.file_dir,
        batch_size=args.batch_size,
        context_length=args.context_length,
        device=device,
        stop_after=args.max_points,
    )
    print(f"wrote {args.output} complete={document['complete']} points={len(document['points'])}", flush=True)


def _read_tables(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"damage tables are missing: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    if not document.get("complete"):
        raise ValueError(f"{path} is an incomplete damage table")
    return document


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


if __name__ == "__main__":
    main()
