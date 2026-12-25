import json
import struct

import numpy as np
import pytest

from bitbudget.quantize import dequantize_weight, quantize_weight
from bitbudget.serialize import MAGIC, build_file, file_nbytes, parse_file
from bitbudget.sizes import payload_nbytes
from bitbudget.spec import QWEN_0_5B, ModelSpec, uniform_allocation

TINY = ModelSpec(
    name="tiny",
    n_layers=1,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)


def test_qwen_has_one_unit_per_linear_and_one_embedding() -> None:
    units = QWEN_0_5B.units()
    assert len(units) == 1 + 24 * 7
    assert units[0].name == "model.embed_tokens.weight"
    assert units[0].kind == "embedding"
    assert sum(unit.kind == "decoder" for unit in units) == 168
    names = [unit.name for unit in units]
    assert len(names) == len(set(names))


def test_qwen_parameter_count_matches_the_checkpoint() -> None:
    weight_params = sum(unit.n_weights for unit in QWEN_0_5B.units())
    fixed_params = sum(tensor.numel for tensor in QWEN_0_5B.fixed_tensors())
    assert weight_params == 493_961_216
    assert fixed_params == 71_552
    assert weight_params + fixed_params == 494_032_768


def test_grouped_widths_divide_every_qwen_input() -> None:
    for unit in QWEN_0_5B.units():
        assert unit.in_features % 128 == 0


def test_embedding_rejects_one_and_two_bits() -> None:
    with pytest.raises(ValueError):
        uniform_allocation(QWEN_0_5B, decoder_bits=4, embedding_bits=1)
    with pytest.raises(ValueError):
        uniform_allocation(QWEN_0_5B, decoder_bits=4, embedding_bits=2)


def test_three_sizes_recomputed_from_shapes() -> None:
    units = QWEN_0_5B.units()
    decoder_n = sum(unit.n_weights for unit in units if unit.kind == "decoder")
    embedding_n = sum(unit.n_weights for unit in units if unit.kind == "embedding")
    fixed = sum(tensor.numel for tensor in QWEN_0_5B.fixed_tensors()) * 2
    assert decoder_n == 357_826_560
    assert embedding_n == 136_134_656
    assert fixed == 143_104

    def grouped(count: int, code_divisor: int) -> int:
        return count // code_divisor + (count // 128) * 4

    fp16 = decoder_n * 2 + embedding_n * 2 + fixed
    two_bit = grouped(decoder_n, 4) + grouped(embedding_n, 2) + fixed
    eight_bit = grouped(decoder_n, 1) + grouped(embedding_n, 1) + fixed
    assert fp16 == 988_065_536
    assert two_bit == 173_103_360
    assert eight_bit == 509_540_608

    assert payload_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 16, 16)) == fp16
    assert payload_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 2, 4)) == two_bit
    assert payload_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 8, 8)) == eight_bit


def test_budget_is_the_whole_file() -> None:
    expected = {
        (2, 4): (173_103_360, 173_179_536),
        (8, 8): (509_540_608, 509_616_833),
        (16, 16): (988_065_536, 988_099_859),
    }
    overheads = []
    for (decoder_bits, embedding_bits), (payload, whole) in expected.items():
        allocation = uniform_allocation(QWEN_0_5B, decoder_bits, embedding_bits)
        assert payload_nbytes(QWEN_0_5B, allocation) == payload
        assert file_nbytes(QWEN_0_5B, allocation) == whole
        overheads.append(whole - payload)
    assert overheads == [76_176, 76_225, 34_323]


def test_written_file_length_equals_the_size_formula() -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=8)
    arrays = {
        unit.name: np.random.default_rng(0).normal(size=(unit.out_features, unit.in_features)).astype(np.float32)
        for unit in TINY.units()
    }
    for tensor in TINY.fixed_tensors():
        arrays[tensor.name] = np.random.default_rng(1).normal(size=(tensor.numel,)).astype(np.float32)
    blob = build_file(TINY, allocation, arrays)
    assert len(blob) == file_nbytes(TINY, allocation)
    assert blob[:4] == MAGIC

    header, tensors = parse_file(blob)
    assert header["model"] == "tiny"
    assert header["group_size"] == 128
    payload = sum(int(entry["nbytes"]) for entry, _ in tensors)
    header_len = struct.unpack_from("<I", blob, 4)[0]
    assert len(blob) == 8 + header_len + payload
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    assert len(encoded) == header_len


@pytest.mark.parametrize("decoder_bits", [1, 2, 4, 8, 16])
def test_every_bit_width_quantizes_to_the_formula(decoder_bits: int) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=decoder_bits, embedding_bits=4 if decoder_bits < 4 else decoder_bits)
    rng = np.random.default_rng(decoder_bits)
    arrays = {
        unit.name: rng.normal(size=(unit.out_features, unit.in_features)).astype(np.float32)
        for unit in TINY.units()
    }
    blob = build_file(TINY, allocation, arrays)
    assert len(blob) == file_nbytes(TINY, allocation)
    parse_file(blob)


def test_zero_filled_file_has_the_same_length() -> None:
    allocation = uniform_allocation(TINY, decoder_bits=1, embedding_bits=4)
    assert len(build_file(TINY, allocation)) == file_nbytes(TINY, allocation)


def test_bf16_writer_rounds_to_nearest_even() -> None:
    allocation = uniform_allocation(TINY, decoder_bits=16, embedding_bits=16)
    bias = np.zeros(TINY.hidden, dtype=np.float32)
    bias[0] = np.array([0x3F800000], dtype=np.uint32).view(np.float32)[0]
    bias[1] = np.array([0x3F808001], dtype=np.uint32).view(np.float32)[0]
    name = "model.layers.0.self_attn.q_proj.bias"
    _, tensors = parse_file(build_file(TINY, allocation, {name: bias}))
    raw = next(data for entry, data in tensors if entry["name"] == name)
    words = np.frombuffer(raw, dtype="<u2")
    assert words[0] == 0x3F80
    assert words[1] == 0x3F81
    assert words[2] == 0


def test_fp16_round_trip_is_within_half_an_ulp_band() -> None:
    weight = np.array([[0.0, 1.0, -2.5, 214.0]], dtype=np.float32)
    weight = np.repeat(weight, 32, axis=1)
    quantized = quantize_weight(weight, 16)
    restored = dequantize_weight(weight.shape, quantized)
    assert np.max(np.abs(restored)) <= np.finfo(np.float16).max
    assert np.allclose(restored, weight.astype(np.float16).astype(np.float32))


def test_eight_bit_group_stores_a_scale_and_a_zero() -> None:
    weight = np.arange(128, dtype=np.float32).reshape(1, 128)
    weight[0, -1] = 255.0
    quantized = quantize_weight(weight, 8)
    assert len(quantized.codes) == 128
    assert len(quantized.scale) == 2
    assert len(quantized.zero) == 2
    restored = dequantize_weight(weight.shape, quantized)
    assert np.allclose(restored, weight)


def test_four_bit_constant_group_restores_the_constant() -> None:
    weight = np.full((1, 128), 3.25, dtype=np.float32)
    quantized = quantize_weight(weight, 4)
    restored = dequantize_weight(weight.shape, quantized)
    assert np.allclose(restored, np.float16(3.25).astype(np.float32))


def test_one_bit_packs_signs_low_bit_first_and_maps_zero_to_positive() -> None:
    weight = np.ones((1, 128), dtype=np.float32)
    weight[0, :8] = np.array([1, -1, 1, 1, -1, -1, 1, 0], dtype=np.float32)
    quantized = quantize_weight(weight, 1)
    assert quantized.codes[0] == 0b11001101
    restored = dequantize_weight(weight.shape, quantized)
    assert restored[0, 1] < 0
    assert restored[0, 7] > 0


def test_grouped_round_to_nearest_stays_inside_half_a_bin() -> None:
    rng = np.random.default_rng(2)
    weight = rng.normal(size=(2, 256)).astype(np.float32)
    quantized = quantize_weight(weight, 4)
    restored = dequantize_weight(weight.shape, quantized)
    scale = np.frombuffer(quantized.scale, dtype=np.float16).astype(np.float32)
    scale = np.repeat(scale.reshape(2, 2), 128, axis=1)
    # A stored code is an integer, so the residual is at most half a bin,
    # plus the fp16 rounding already baked into the stored scale and zero.
    assert np.max(np.abs(restored - weight)) <= np.max(scale) / 2 + 0.05
