"""Exact serialized size of an Allocation.

The arithmetic here is independent of the byte writer. Tests check that a
written file has this many bytes.
"""

from bitbudget.spec import GROUP_SIZE, Allocation, ModelSpec, Unit


def weight_payload_nbytes(unit: Unit, bits: int) -> int:
    """Bytes of packed codes plus fp16 scales and zeros for one Unit."""
    count = unit.n_weights
    if bits == 16:
        return count * 2
    if bits not in (8, 4, 2, 1):
        raise ValueError(f"unsupported bit-width {bits}")
    if unit.in_features % GROUP_SIZE != 0:
        raise ValueError(
            f"{unit.name} in_features {unit.in_features} is not a multiple of {GROUP_SIZE}"
        )
    groups = unit.out_features * (unit.in_features // GROUP_SIZE)
    if bits == 8:
        return count + groups * 4
    if bits == 4:
        return count // 2 + groups * 4
    if bits == 2:
        return count // 4 + groups * 4
    return count // 8 + groups * 2


def fixed_payload_nbytes(spec: ModelSpec) -> int:
    """Norms and biases stay bfloat16, two bytes each."""
    return sum(tensor.numel for tensor in spec.fixed_tensors()) * 2


def payload_nbytes(spec: ModelSpec, allocation: Allocation) -> int:
    total = fixed_payload_nbytes(spec)
    for unit in spec.units():
        total += weight_payload_nbytes(unit, allocation.bit_width(unit))
    return total
