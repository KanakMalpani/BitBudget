"""Write an Allocation to a file whose length is the Budget's byte count.

Norms and biases are stored as bfloat16 and do not take a bit-width.
Omitted arrays are zero-filled, which keeps the length identical to a real payload.
``write_file`` puts that file on disk. ``read_model`` restores the
round-to-nearest weights and the bfloat16 norms and biases.
"""

import json
import os
import struct
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping

import numpy as np

from bitbudget.quantize import QuantizedWeight, dequantize_weight, quantize_weight
from bitbudget.sizes import weight_payload_nbytes
from bitbudget.spec import GROUP_SIZE, Allocation, FixedTensor, ModelSpec, Unit

# Keep the original MPQ1 magic so files written before the BitBudget rename still load.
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
    blob = b"".join(_as_bytes(part) for part in _iter_parts(spec, allocation, arrays or {}))
    if len(blob) != file_nbytes(spec, allocation):
        raise RuntimeError("writer length disagrees with the size formula")
    return blob


def write_file(
    path: str | Path,
    spec: ModelSpec,
    allocation: Allocation,
    arrays: Mapping[str, np.ndarray] | None = None,
) -> int:
    """Write the serialized file and return its byte count.

    That count is ``file_nbytes``. A weight that is omitted is a hole of
    zeros, so the file is the same length as one that carries a real payload.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = file_nbytes(spec, allocation)
    written = 0
    with destination.open("wb") as handle:
        for part in _iter_parts(spec, allocation, arrays or {}):
            written += _write_part(handle, part)
    size = destination.stat().st_size
    if written != expected or size != expected:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"wrote {written} bytes and stat reports {size}, file_nbytes is {expected}")
    return size


def read_model(path: str | Path, spec: ModelSpec) -> dict[str, np.ndarray]:
    """Restore round-to-nearest weights and bfloat16 norms and biases.

    The Allocation is the bit-width stored on each weight. The file's byte
    count has to equal ``file_nbytes`` for that Allocation.
    """

    source = Path(path)
    data = source.read_bytes()
    header, tensors = parse_file(data)
    if header.get("format") != 1:
        raise ValueError(f"unsupported MPQ format {header.get('format')}")
    if header.get("model") != spec.name:
        raise ValueError(f"file model is {header.get('model')}, expected {spec.name}")
    if header.get("group_size") != GROUP_SIZE:
        raise ValueError(f"file group size is {header.get('group_size')}, expected {GROUP_SIZE}")
    allocation = _allocation_from_header(spec, header)
    expected = file_nbytes(spec, allocation)
    size = source.stat().st_size
    if len(data) != expected or size != expected:
        raise ValueError(f"file is {size} bytes, file_nbytes is {expected}")
    return _restore(spec, tensors)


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


class _ZeroSpan:
    """A run of zero bytes. On disk it is a hole, so a Qwen file does not occupy its Budget."""

    def __init__(self, n: int) -> None:
        self.n = n


def _as_bytes(part: bytes | _ZeroSpan) -> bytes:
    if isinstance(part, _ZeroSpan):
        return bytes(part.n)
    return part


def _write_part(handle: BinaryIO, part: bytes | _ZeroSpan) -> int:
    if isinstance(part, _ZeroSpan):
        if part.n <= 0:
            return 0
        handle.seek(part.n - 1, os.SEEK_CUR)
        handle.write(b"\x00")
        return part.n
    return handle.write(part)


def _iter_parts(
    spec: ModelSpec,
    allocation: Allocation,
    values: Mapping[str, np.ndarray],
) -> Iterator[bytes | _ZeroSpan]:
    header = _header_bytes(spec, allocation)
    yield MAGIC
    yield struct.pack("<I", len(header))
    yield header
    for unit in spec.units():
        yield _unit_payload(unit, allocation.bit_width(unit), values.get(unit.name))
    for tensor in spec.fixed_tensors():
        yield _fixed_payload(tensor, values.get(tensor.name))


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


def _unit_payload(unit: Unit, bits: int, values: np.ndarray | None) -> bytes | _ZeroSpan:
    expected = weight_payload_nbytes(unit, bits)
    if values is None:
        return _ZeroSpan(expected)
    matrix = np.ascontiguousarray(values, dtype=np.float32)
    if matrix.shape != (unit.out_features, unit.in_features):
        raise ValueError(f"{unit.name} has shape {matrix.shape}, expected {(unit.out_features, unit.in_features)}")
    quantized = quantize_weight(matrix, bits)
    payload = quantized.codes + quantized.scale + quantized.zero
    if len(payload) != expected:
        raise RuntimeError(f"{unit.name} quantized to {len(payload)} bytes, formula says {expected}")
    return payload


def _fixed_payload(tensor: FixedTensor, values: np.ndarray | None) -> bytes | _ZeroSpan:
    if values is None:
        return _ZeroSpan(tensor.numel * 2)
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if flat.size != tensor.numel:
        raise ValueError(f"{tensor.name} has {flat.size} values, expected {tensor.numel}")
    return _f32_to_bf16_bytes(flat)


def _f32_to_bf16_bytes(values: np.ndarray) -> bytes:
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).copy()
    least_bit = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + least_bit
    return (rounded >> np.uint32(16)).astype(np.uint16).tobytes()


def _bf16_bytes_to_f32(payload: bytes) -> np.ndarray:
    words = np.frombuffer(payload, dtype="<u2")
    return (words.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()


def _allocation_from_header(spec: ModelSpec, header: Mapping[str, object]) -> Allocation:
    tensors = header["tensors"]
    if not isinstance(tensors, list):
        raise ValueError("file header has no tensor list")
    weights = [entry for entry in tensors if isinstance(entry, dict) and entry.get("role") == "weight"]
    units = spec.units()
    if len(weights) != len(units):
        raise ValueError(f"file has {len(weights)} weight tensors, spec has {len(units)} Units")
    bits: dict[str, int] = {}
    for unit, entry in zip(units, weights, strict=True):
        if entry.get("name") != unit.name:
            raise ValueError(f"file weight {entry.get('name')} does not match {unit.name}")
        bits[unit.name] = int(entry["bits"])
    allocation = Allocation(bits)
    # bit_width rejects a width the Unit is not allowed to store.
    for unit in units:
        allocation.bit_width(unit)
    return allocation


def _restore(
    spec: ModelSpec,
    tensors: list[tuple[dict[str, object], bytes]],
) -> dict[str, np.ndarray]:
    stored: dict[str, tuple[dict[str, object], bytes]] = {}
    for entry, payload in tensors:
        name = str(entry["name"])
        if name in stored:
            raise ValueError(f"duplicate tensor {name}")
        if len(payload) != int(entry["nbytes"]):
            raise ValueError(f"{name} is {len(payload)} bytes, header says {entry['nbytes']}")
        stored[name] = (entry, payload)

    restored: dict[str, np.ndarray] = {}
    for unit in spec.units():
        try:
            entry, codes = stored.pop(unit.name)
        except KeyError as exc:
            raise ValueError(f"file is missing {unit.name}") from exc
        bits = int(entry["bits"])
        shape = [unit.out_features, unit.in_features]
        if list(entry["shape"]) != shape:
            raise ValueError(f"{unit.name} has shape {entry['shape']}, expected {shape}")
        if bits == 16:
            if entry.get("dtype") != "fp16":
                raise ValueError(f"{unit.name} dtype is {entry.get('dtype')}, expected fp16")
            quantized = QuantizedWeight(bits=16, codes=codes, scale=b"", zero=b"")
        elif bits in (8, 4, 2, 1):
            if entry.get("dtype") != f"uint{bits}":
                raise ValueError(f"{unit.name} dtype is {entry.get('dtype')}, expected uint{bits}")
            scale = _take_auxiliary(stored, f"{unit.name}.scale", "scale")
            zero = b""
            if bits in (8, 4, 2):
                zero = _take_auxiliary(stored, f"{unit.name}.zero", "zero")
            quantized = QuantizedWeight(bits=bits, codes=codes, scale=scale, zero=zero)
        else:
            raise ValueError(f"unsupported bit-width {bits}")
        restored[unit.name] = dequantize_weight((unit.out_features, unit.in_features), quantized)

    for tensor in spec.fixed_tensors():
        try:
            entry, payload = stored.pop(tensor.name)
        except KeyError as exc:
            raise ValueError(f"file is missing {tensor.name}") from exc
        if entry.get("role") != "fixed" or entry.get("dtype") != "bf16":
            raise ValueError(f"{tensor.name} is not a bfloat16 fixed tensor")
        if int(entry["nbytes"]) != tensor.numel * 2 or list(entry["shape"]) != [tensor.numel]:
            raise ValueError(f"{tensor.name} does not match the spec")
        restored[tensor.name] = _bf16_bytes_to_f32(payload)
    if stored:
        extra = ", ".join(sorted(stored))
        raise ValueError(f"file has tensors the spec does not list: {extra}")
    return restored


def _take_auxiliary(
    stored: dict[str, tuple[dict[str, object], bytes]],
    name: str,
    role: str,
) -> bytes:
    try:
        entry, payload = stored.pop(name)
    except KeyError as exc:
        raise ValueError(f"file is missing {name}") from exc
    if entry.get("role") != role or entry.get("dtype") != "fp16":
        raise ValueError(f"{name} is not an fp16 {role}")
    return payload
