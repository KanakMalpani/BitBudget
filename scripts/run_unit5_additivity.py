"""Sample mixed Allocations and compare the sum of Unit damages to the joint KL.

The default draw is 50 Allocations, five at each of the ten sweep Budgets,
from Generator seed 0. Held-out KL is always reported. WikiText-2 perplexity
is reported only with ``--perplexity``.
"""

import argparse
import json
from pathlib import Path

import torch

from bitbudget.damage import run_additivity
from bitbudget.load import load_calibration, load_held_out, load_reference, load_tokenizer
from bitbudget.spec import QWEN_0_5B
from bitbudget.sweep import spec_budgets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unit 5: does the sum of Unit damages track joint KL?")
    parser.add_argument("--tables", type=Path, default=Path("results/tables.json"))
    parser.add_argument("--output", type=Path, default=Path("results/additivity.json"))
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--perplexity", action="store_true")
    args = parser.parse_args(argv)
    device = _device(args.device)
    tables = _read_tables(args.tables)
    tokenizer = load_tokenizer()
    calibration = load_calibration(tokenizer)
    held_out = load_held_out(tokenizer)
    model = load_reference().to(device=device, dtype=torch.float32)
    budgets, _floor = spec_budgets(QWEN_0_5B)
    perplexity_ids = torch.from_numpy(held_out.input_ids) if args.perplexity else None
    document = run_additivity(
        model,
        QWEN_0_5B,
        tables,
        torch.from_numpy(calibration.input_ids),
        budgets=budgets,
        n=args.n,
        seed=args.seed,
        batch_size=args.batch_size,
        device=device,
        output_path=args.output,
        perplexity_ids=perplexity_ids,
        held_out_ids=torch.from_numpy(held_out.input_ids),
        context_length=args.context_length,
    )
    summary = document["summary"]
    print(
        f"wrote {args.output} n={summary['n']} pearson_r={summary['pearson_r']} "
        f"spearman_rho={summary['spearman_rho']}",
        flush=True,
    )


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
