"""Round-to-nearest quantizers for one Unit.

16-bit is fp16. 8-bit, 4-bit, and 2-bit are group-128 asymmetric along
the input dimension, with an fp16 scale and an fp16 zero. 1-bit is the sign
times the mean absolute value in each group.
A zero weight takes the positive sign, because one bit cannot store a third state.
"""

from dataclasses import dataclass

import numpy as np

from bitbudget.spec import GROUP_SIZE

_FP16_MAX = float(np.finfo(np.float16).max)


@dataclass(frozen=True)
class QuantizedWeight:
    bits: int
    codes: bytes
    scale: bytes
    zero: bytes


def quantize_weight(weight: np.ndarray, bits: int) -> QuantizedWeight:
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("a Unit weight is a 2-D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("weight contains a non-finite value")
    if bits == 16:
        return _quantize_fp16(matrix)
    if bits == 8:
        return _quantize_grouped(matrix, levels=255, bits=8)
    if bits == 4:
        return _quantize_grouped(matrix, levels=15, bits=4)
    if bits == 2:
        return _quantize_grouped(matrix, levels=3, bits=2)
    if bits == 1:
        return _quantize_sign(matrix)
    raise ValueError(f"unsupported bit-width {bits}")


def dequantize_weight(matrix_shape: tuple[int, int], quantized: QuantizedWeight) -> np.ndarray:
    out_features, in_features = matrix_shape
    if quantized.bits == 16:
        return np.frombuffer(quantized.codes, dtype=np.float16).astype(np.float32).reshape(matrix_shape)
    if quantized.bits in (8, 4, 2, 1):
        width = {8: 8, 4: 4, 2: 2, 1: 1}[quantized.bits]
        flat = _unpack_lowbits(quantized.codes, width, out_features * in_features).astype(np.float32)
        codes = flat.reshape(matrix_shape)
        scale = np.frombuffer(quantized.scale, dtype=np.float16).astype(np.float32)
        scale = scale.reshape(out_features, in_features // GROUP_SIZE)
        expanded = np.repeat(scale, GROUP_SIZE, axis=1)
        if quantized.bits == 1:
            signs = np.where(codes > 0, 1.0, -1.0)
            return signs * expanded
        zero = np.frombuffer(quantized.zero, dtype=np.float16).astype(np.float32)
        zero = np.repeat(zero.reshape(out_features, in_features // GROUP_SIZE), GROUP_SIZE, axis=1)
        return codes * expanded + zero
    raise ValueError(f"unsupported bit-width {quantized.bits}")


def _quantize_fp16(matrix: np.ndarray) -> QuantizedWeight:
    if np.max(np.abs(matrix)) > _FP16_MAX:
        raise ValueError("weight does not fit in fp16")
    codes = np.ascontiguousarray(matrix.astype(np.float16)).tobytes()
    return QuantizedWeight(bits=16, codes=codes, scale=b"", zero=b"")


def _quantize_grouped(matrix: np.ndarray, levels: int, bits: int) -> QuantizedWeight:
    out_features, in_features = matrix.shape
    if in_features % GROUP_SIZE != 0:
        raise ValueError(f"in_features {in_features} is not a multiple of {GROUP_SIZE}")
    grouped = matrix.reshape(out_features, in_features // GROUP_SIZE, GROUP_SIZE)
    low = grouped.min(axis=2)
    high = grouped.max(axis=2)
    span = high - low
    scale = np.where(span > 0, span / float(levels), 0.0).astype(np.float32)
    stored_scale = scale.astype(np.float16)
    stored_zero = low.astype(np.float16)
    safe_scale = stored_scale.astype(np.float32)
    numer = grouped - stored_zero.astype(np.float32)[:, :, None]
    divisor = np.where(safe_scale > 0, safe_scale, 1.0)
    raw = np.rint(numer / divisor[:, :, None])
    raw = np.where(safe_scale[:, :, None] > 0, raw, 0.0)
    codes = np.clip(raw, 0, levels).astype(np.uint8)
    packed = _pack_lowbits(codes.reshape(-1), bits)
    return QuantizedWeight(
        bits=bits,
        codes=packed.tobytes(),
        scale=np.ascontiguousarray(stored_scale).tobytes(),
        zero=np.ascontiguousarray(stored_zero).tobytes(),
    )


def _quantize_sign(matrix: np.ndarray) -> QuantizedWeight:
    out_features, in_features = matrix.shape
    if in_features % GROUP_SIZE != 0:
        raise ValueError(f"in_features {in_features} is not a multiple of {GROUP_SIZE}")
    grouped = matrix.reshape(out_features, in_features // GROUP_SIZE, GROUP_SIZE)
    alpha = np.mean(np.abs(grouped), axis=2).astype(np.float32).astype(np.float16)
    signs = (matrix >= 0).astype(np.uint8)
    packed = _pack_lowbits(signs.reshape(-1), 1)
    return QuantizedWeight(bits=1, codes=packed.tobytes(), scale=np.ascontiguousarray(alpha).tobytes(), zero=b"")


def _pack_lowbits(codes: np.ndarray, bits: int) -> np.ndarray:
    flat = np.ascontiguousarray(codes, dtype=np.uint8).ravel()
    per_byte = 8 // bits
    if flat.size % per_byte != 0:
        raise ValueError(f"{flat.size} values do not fill whole bytes at {bits} bits")
    lanes = flat.reshape(-1, per_byte)
    packed = np.zeros(lanes.shape[0], dtype=np.uint8)
    for lane in range(per_byte):
        packed |= lanes[:, lane] << (bits * lane)
    return packed


def _unpack_lowbits(payload: bytes, bits: int, count: int) -> np.ndarray:
    per_byte = 8 // bits
    packed = np.frombuffer(payload, dtype=np.uint8)
    mask = (1 << bits) - 1
    lanes = [((packed >> (bits * lane)) & mask) for lane in range(per_byte)]
    stacked = np.stack(lanes, axis=1).reshape(-1)
    return stacked[:count]
