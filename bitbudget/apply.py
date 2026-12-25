"""Quantize every Unit at the bit-width its Allocation assigns.

Round-to-nearest is the only quantizer in this version. Norms and biases
are not Units, so they are left for the file writer.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from bitbudget.quantize import QuantizedWeight, quantize_weight
from bitbudget.spec import Allocation, ModelSpec


@dataclass(frozen=True)
class AppliedUnit:
    """One Unit after its Allocation bit-width has been applied."""

    name: str
    bits: int
    quantized: QuantizedWeight


def apply_allocation(
    spec: ModelSpec,
    allocation: Allocation,
    arrays: Mapping[str, np.ndarray],
) -> tuple[AppliedUnit, ...]:
    """Quantize each Unit with the bit-width `allocation` gives it.

    Every Unit in `spec` must be present. A decoder Unit is 1, 2, 4, 8, or
    16 bits. The Embedding is 4, 8, or 16 bits.
    """

    applied: list[AppliedUnit] = []
    for unit in spec.units():
        try:
            values = arrays[unit.name]
        except KeyError as exc:
            raise KeyError(f"apply is missing {unit.name}") from exc
        bits = allocation.bit_width(unit)
        matrix = np.asarray(values)
        if matrix.shape != (unit.out_features, unit.in_features):
            raise ValueError(
                f"{unit.name} has shape {matrix.shape}, expected {(unit.out_features, unit.in_features)}"
            )
        applied.append(AppliedUnit(name=unit.name, bits=bits, quantized=quantize_weight(matrix, bits)))
    return tuple(applied)
