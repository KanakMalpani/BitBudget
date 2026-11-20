"""Write an Allocation to a file whose length is the Budget's byte count.

Norms and biases are stored as bfloat16 and do not take a bit-width.
Omitted arrays are zero-filled, which keeps the length identical to a real payload.
"""

import json
import struct
from typing import Mapping

import numpy as np

from mpq.quantize import quantize_weight
from mpq.sizes import weight_payload_nbytes
from mpq.spec import GROUP_SIZE, Allocation, FixedTensor, ModelSpec, Unit

MAGIC = b"MPQ1"
_HEADER = struct.Struct("<4sI")


def file_nbytes(spec: ModelSpec, allocation: Allocation) -> int:
    header = _header_bytes(spec, allocation)
    return _HEADER.size + len(header) + _payload_nbytes(spec, allocation)


def build_file(
    spec: ModelSpec,
    allocation: Allocation,
    arrays: Mapping[str, np.ndarray] | None = None,
) -> bytes:
    values = arrays or {}
    header = _header_bytes(spec, allocation)
    parts = [MAGIC, struct.pack("<I", len(header)), header]
    for unit in spec.units():
        parts.append(_unit_payload(unit, allocation.bit_width(unit), values.get(unit.name)))
    for tensor in spec.fixed_tensors():
        parts.append(_fixed_payload(tensor, values.get(tensor.name)))
    blob = b"".join(parts)
    if len(blob) != file_nbytes(spec, allocation):
        raise RuntimeError("writer length disagrees with the size formula")
    return blob


def parse_file(data: bytes) -> tuple[dict[str, object], list[tuple[dict[str, object], bytes]]]:
    if len(data) < _HEADER.size or data[:4] != MAGIC:
        raise ValueError("not an MPQ1 file")
    header_len = struct.unpack_from("<I", data, 4)[0]
    start = _HEADER.size
    header = json.loads(data[start : start + header_len])
    cursor = start + header_len
    tensors: list[tuple[dict[str, object], bytes]] = []
    for entry in header["tensors"]:
        nbytes = int(entry["nbytes"])
        tensors.append((entry, data[cursor : cursor + nbytes]))
        cursor += nbytes
    if cursor != len(data):
        raise ValueError("file length does not match the tensors in the header")
    return header, tensors


def _payload_nbytes(spec: ModelSpec, allocation: Allocation) -> int:
    total = 0
    for unit in spec.units():
        total += weight_payload_nbytes(unit, allocation.bit_width(unit))
    total += sum(tensor.numel * 2 for tensor in spec.fixed_tensors())
    return total


def _header_bytes(spec: ModelSpec, allocation: Allocation) -> bytes:
    tensors: list[dict[str, object]] = []
    for unit in spec.units():
        bits = allocation.bit_width(unit)
        tensors.extend(_unit_entries(unit, bits))
    for tensor in spec.fixed_tensors():
        tensors.append(
            {
                "name": tensor.name,
                "role": "fixed",
                "dtype": "bf16",
                "shape": [tensor.numel],
                "nbytes": tensor.numel * 2,
            }
        )
    document = {
        "format": 1,
        "model": spec.name,
        "group_size": GROUP_SIZE,
        "tensors": tensors,
    }
    return json.dumps(document, separators=(",", ":")).encode("utf-8")


def _unit_entries(unit: Unit, bits: int) -> list[dict[str, object]]:
    count = unit.n_weights
    entries: list[dict[str, object]] = []
    if bits == 16:
        entries.append(_entry(unit.name, "weight", "fp16", [unit.out_features, unit.in_features], count * 2, bits))
        return entries
    groups = unit.out_features * (unit.in_features // GROUP_SIZE)
    code_bytes = {8: count, 4: count // 2, 2: count // 4, 1: count // 8}[bits]
    entries.append(
        _entry(unit.name, "weight", f"uint{bits}", [unit.out_features, unit.in_features], code_bytes, bits)
    )
    entries.append(
        _entry(f"{unit.name}.scale", "scale", "fp16", [unit.out_features, unit.in_features // GROUP_SIZE], groups * 2, bits)
    )
    if bits in (8, 4, 2):
        entries.append(
            _entry(f"{unit.name}.zero", "zero", "fp16", [unit.out_features, unit.in_features // GROUP_SIZE], groups * 2, bits)
        )
    return entries


def _entry(name: str, role: str, dtype: str, shape: list[int], nbytes: int, bits: int) -> dict[str, object]:
    return {"name": name, "role": role, "dtype": dtype, "bits": bits, "shape": shape, "nbytes": nbytes}


def _unit_payload(unit: Unit, bits: int, values: np.ndarray | None) -> bytes:
    expected = weight_payload_nbytes(unit, bits)
    if values is None:
        return bytes(expected)
    matrix = np.ascontiguousarray(values, dtype=np.float32)
    if matrix.shape != (unit.out_features, unit.in_features):
        raise ValueError(f"{unit.name} has shape {matrix.shape}, expected {(unit.out_features, unit.in_features)}")
    quantized = quantize_weight(matrix, bits)
    payload = quantized.codes + quantized.scale + quantized.zero
    if len(payload) != expected:
        raise RuntimeError(f"{unit.name} quantized to {len(payload)} bytes, formula says {expected}")
    return payload


def _fixed_payload(tensor: FixedTensor, values: np.ndarray | None) -> bytes:
    if values is None:
        return bytes(tensor.numel * 2)
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if flat.size != tensor.numel:
        raise ValueError(f"{tensor.name} has {flat.size} values, expected {tensor.numel}")
    return _f32_to_bf16_bytes(flat)


def _f32_to_bf16_bytes(values: np.ndarray) -> bytes:
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).copy()
    least_bit = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + least_bit
    return (rounded >> np.uint32(16)).astype(np.uint16).tobytes()
