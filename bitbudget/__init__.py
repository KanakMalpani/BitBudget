"""Mixed-precision bit allocation for a small language model."""

from bitbudget.apply import AppliedUnit, apply_allocation
from bitbudget.load import (
    CalibrationText,
    HeldOutText,
    load_calibration,
    load_held_out,
    load_reference,
    load_tokenizer,
    sequence_overlap_count,
)
from bitbudget.quantize import quantize_weight
from bitbudget.search import (
    SolvedAllocation,
    UniformBaseline,
    exact_allocation,
    greedy_allocation,
    toy_dp_allocation,
    uniform_baseline,
)
from bitbudget.serialize import build_file, file_nbytes, parse_file, read_model, write_file
from bitbudget.spec import QWEN_0_5B, Allocation, ModelSpec, uniform_allocation

__all__ = [
    "Allocation",
    "AppliedUnit",
    "CalibrationText",
    "HeldOutText",
    "ModelSpec",
    "QWEN_0_5B",
    "SolvedAllocation",
    "UniformBaseline",
    "apply_allocation",
    "build_file",
    "exact_allocation",
    "file_nbytes",
    "greedy_allocation",
    "load_calibration",
    "load_held_out",
    "load_reference",
    "load_tokenizer",
    "parse_file",
    "quantize_weight",
    "read_model",
    "sequence_overlap_count",
    "toy_dp_allocation",
    "uniform_allocation",
    "uniform_baseline",
    "write_file",
]
