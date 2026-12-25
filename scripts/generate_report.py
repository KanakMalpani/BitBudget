"""Write the Pareto report, heatmap, and additivity summary from results/*.json."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bitbudget.report import generate_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    generate_report(args.results, args.output)
    print(args.output / "REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
