"""Apply an Allocation and write the file whose length is the Budget.

The bytes on disk are the round-to-nearest weights. Their length is
``file_nbytes`` for every legal bit-width and for a mixed Allocation.
"""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from bitbudget.apply import apply_allocation
from bitbudget.quantize import dequantize_weight
from bitbudget.serialize import MAGIC, build_file, file_nbytes, parse_file, read_model, write_file
from bitbudget.sizes import payload_nbytes
from bitbudget.spec import QWEN_0_5B, Allocation, ModelSpec, uniform_allocation

TINY = ModelSpec(
    name="tiny",
    n_layers=1,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)

_PUBLISHED = {
    (2, 4): (173_103_360, 173_179_536),
    (8, 8): (509_540_608, 509_616_833),
    (16, 16): (988_065_536, 988_099_859),
}

REPORT = Path(__file__).resolve().parents[1] / "results" / "unit2_apply_serialize_verification.json"


def _fill(spec: ModelSpec, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    for unit in spec.units():
        arrays[unit.name] = rng.normal(size=(unit.out_features, unit.in_features)).astype(np.float32)
    for tensor in spec.fixed_tensors():
        arrays[tensor.name] = rng.normal(size=(tensor.numel,)).astype(np.float32)
    return arrays


def _mixed_bits(spec: ModelSpec) -> dict[str, int]:
    """One of every decoder width, and an 8-bit Embedding."""

    cycle = (1, 2, 4, 8, 16)
    bits: dict[str, int] = {}
    decoder = 0
    for unit in spec.units():
        if unit.kind == "embedding":
            bits[unit.name] = 8
        else:
            bits[unit.name] = cycle[decoder % len(cycle)]
            decoder += 1
    return bits


def _qwen_mixed() -> Allocation:
    bits: dict[str, int] = {}
    for index, unit in enumerate(QWEN_0_5B.units()):
        if unit.kind == "embedding":
            bits[unit.name] = 4
        elif index == 1:
            bits[unit.name] = 8
        else:
            bits[unit.name] = 2
    return Allocation(bits)


def _stored(blob: bytes) -> dict[str, bytes]:
    _, tensors = parse_file(blob)
    return {str(entry["name"]): payload for entry, payload in tensors}


def test_apply_quantizes_each_unit_at_its_own_bit_width() -> None:
    arrays = _fill(TINY, seed=3)
    names = {unit.name: unit for unit in TINY.units()}
    embedding = "model.embed_tokens.weight"
    query = "model.layers.0.self_attn.q_proj.weight"
    key = "model.layers.0.self_attn.k_proj.weight"
    value = "model.layers.0.self_attn.v_proj.weight"
    output = "model.layers.0.self_attn.o_proj.weight"

    arrays[embedding] = np.full(names[embedding].n_weights, 3.25, dtype=np.float32).reshape(
        names[embedding].out_features, names[embedding].in_features
    )
    query_weight = np.ones((names[query].out_features, names[query].in_features), dtype=np.float32)
    query_weight[0, :8] = np.array([1, -1, 1, 1, -1, -1, 1, 0], dtype=np.float32)
    arrays[query] = query_weight
    key_weight = np.resize(np.array([0, 1, 2, 3], dtype=np.float32), names[key].n_weights).reshape(
        names[key].out_features, names[key].in_features
    )
    arrays[key] = key_weight
    value_weight = np.zeros((names[value].out_features, names[value].in_features), dtype=np.float32)
    ramp = np.arange(128, dtype=np.float32)
    ramp[-1] = 255.0
    value_weight[0] = ramp
    arrays[value] = value_weight
    output_weight = np.zeros((names[output].out_features, names[output].in_features), dtype=np.float32)
    output_weight[0, :4] = np.array([0.0, 1.0, -2.5, 214.0], dtype=np.float32)
    arrays[output] = output_weight

    bits = _mixed_bits(TINY)
    bits[embedding] = 4
    bits[query] = 1
    bits[key] = 2
    bits[value] = 8
    bits[output] = 16
    applied = {item.name: item for item in apply_allocation(TINY, Allocation(bits), arrays)}

    assert applied[query].bits == 1
    assert applied[query].quantized.codes[0] == 0b11001101
    assert applied[query].quantized.zero == b""
    restored_query = dequantize_weight(query_weight.shape, applied[query].quantized)
    assert restored_query[0, 1] < 0
    assert restored_query[0, 7] > 0

    restored_key = dequantize_weight(key_weight.shape, applied[key].quantized)
    assert applied[key].bits == 2
    assert np.array_equal(restored_key, key_weight)

    restored_value = dequantize_weight(value_weight.shape, applied[value].quantized)
    assert applied[value].bits == 8
    assert np.array_equal(restored_value[0], ramp)

    restored_output = dequantize_weight(output_weight.shape, applied[output].quantized)
    assert applied[output].bits == 16
    assert applied[output].quantized.scale == b""
    assert np.array_equal(restored_output, output_weight.astype(np.float16).astype(np.float32))

    restored_embedding = dequantize_weight(arrays[embedding].shape, applied[embedding].quantized)
    assert applied[embedding].bits == 4
    assert np.allclose(restored_embedding, np.float16(3.25).astype(np.float32))


def test_apply_rejects_a_missing_unit_a_bad_shape_and_a_non_finite_weight() -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    arrays = _fill(TINY, seed=4)
    missing = dict(arrays)
    del missing[TINY.units()[0].name]
    with pytest.raises(KeyError):
        apply_allocation(TINY, allocation, missing)

    reshaped = dict(arrays)
    unit = TINY.units()[1]
    reshaped[unit.name] = np.zeros((1, 1), dtype=np.float32)
    with pytest.raises(ValueError):
        apply_allocation(TINY, allocation, reshaped)

    poisoned = dict(arrays)
    poisoned[unit.name] = arrays[unit.name].copy()
    poisoned[unit.name][0, 0] = np.inf
    with pytest.raises(ValueError):
        apply_allocation(TINY, allocation, poisoned)


def test_apply_rejects_an_embedding_below_four_bits() -> None:
    arrays = _fill(TINY, seed=5)
    for width in (1, 2):
        bits = {unit.name: (width if unit.kind == "embedding" else 4) for unit in TINY.units()}
        with pytest.raises(ValueError):
            apply_allocation(TINY, Allocation(bits), arrays)


def test_apply_quantizes_a_noncontiguous_matrix() -> None:
    allocation = uniform_allocation(TINY, decoder_bits=8, embedding_bits=8)
    arrays = _fill(TINY, seed=6)
    unit = TINY.units()[0]
    wide = np.random.default_rng(6).normal(size=(unit.out_features, unit.in_features * 2)).astype(np.float32)
    sliced = wide[:, ::2]
    assert not sliced.flags.c_contiguous
    arrays[unit.name] = sliced
    applied = {item.name: item for item in apply_allocation(TINY, allocation, arrays)}
    contiguous = np.ascontiguousarray(sliced)
    from_contiguous = apply_allocation(TINY, allocation, {**arrays, unit.name: contiguous})
    match = next(item for item in from_contiguous if item.name == unit.name)
    assert applied[unit.name].quantized.codes == match.quantized.codes
    assert applied[unit.name].quantized.scale == match.quantized.scale
    assert applied[unit.name].quantized.zero == match.quantized.zero


@pytest.mark.parametrize("decoder_bits", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("embedding_bits", [4, 8, 16])
def test_on_disk_size_equals_file_nbytes_for_every_legal_width(
    tmp_path: Path, decoder_bits: int, embedding_bits: int
) -> None:
    allocation = uniform_allocation(TINY, decoder_bits, embedding_bits)
    arrays = _fill(TINY, seed=decoder_bits * 10 + embedding_bits)
    path = tmp_path / "nested" / "model.mpq"
    written = write_file(path, TINY, allocation, arrays)
    expected = file_nbytes(TINY, allocation)
    assert written == expected
    assert path.stat().st_size == expected
    assert path.read_bytes() == build_file(TINY, allocation, arrays)
    assert path.read_bytes()[:4] == MAGIC


def test_mixed_file_on_disk_equals_file_nbytes_and_round_trips(tmp_path: Path) -> None:
    allocation = Allocation(_mixed_bits(TINY))
    arrays = _fill(TINY, seed=7)
    path = tmp_path / "mixed.mpq"
    assert write_file(path, TINY, allocation, arrays) == file_nbytes(TINY, allocation)
    assert path.stat().st_size == file_nbytes(TINY, allocation)

    blob = path.read_bytes()
    stored = _stored(blob)
    applied = apply_allocation(TINY, allocation, arrays)
    for item in applied:
        assert stored[item.name] == item.quantized.codes
        if item.bits == 16:
            assert f"{item.name}.scale" not in stored
            assert f"{item.name}.zero" not in stored
        else:
            assert stored[f"{item.name}.scale"] == item.quantized.scale
        if item.bits in (8, 4, 2):
            assert stored[f"{item.name}.zero"] == item.quantized.zero
        else:
            assert f"{item.name}.zero" not in stored

    restored = read_model(path, TINY)
    for item in applied:
        unit = next(candidate for candidate in TINY.units() if candidate.name == item.name)
        expected = dequantize_weight((unit.out_features, unit.in_features), item.quantized)
        assert np.array_equal(restored[item.name], expected)
    for tensor in TINY.fixed_tensors():
        words = np.frombuffer(stored[tensor.name], dtype="<u2")
        assert np.array_equal(restored[tensor.name], (words.astype(np.uint32) << np.uint32(16)).view(np.float32))


def test_fixed_tensors_round_trip_as_nearest_even_bf16(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=16, embedding_bits=16)
    arrays = _fill(TINY, seed=8)
    name = "model.layers.0.self_attn.q_proj.bias"
    bias = np.zeros(TINY.hidden, dtype=np.float32)
    bias[0] = np.array([0x3F800000], dtype=np.uint32).view(np.float32)[0]
    bias[1] = np.array([0x3F808001], dtype=np.uint32).view(np.float32)[0]
    arrays[name] = bias
    path = tmp_path / "bf16.mpq"
    write_file(path, TINY, allocation, arrays)
    restored = read_model(path, TINY)
    words = restored[name].view(np.uint32)
    assert int(words[0] >> 16) == 0x3F80
    assert int(words[1] >> 16) == 0x3F81
    assert int(words[2] >> 16) == 0
    assert path.stat().st_size == file_nbytes(TINY, allocation)


def test_zero_filled_file_on_disk_has_the_same_length(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=1, embedding_bits=4)
    path = tmp_path / "zeros.mpq"
    assert write_file(path, TINY, allocation) == file_nbytes(TINY, allocation)
    assert path.stat().st_size == len(build_file(TINY, allocation))
    assert path.read_bytes() == build_file(TINY, allocation)


def test_read_model_rejects_a_file_whose_length_is_not_the_budget(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=8)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=9))
    data = path.read_bytes()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        read_model(path, TINY)
    path.write_bytes(data + b"\x00")
    with pytest.raises(ValueError):
        read_model(path, TINY)


def test_read_model_rejects_a_different_model_name(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=10))
    patched = path.read_bytes().replace(b'"model":"tiny"', b'"model":"xxxx"', 1)
    assert len(patched) == path.stat().st_size
    path.write_bytes(patched)
    with pytest.raises(ValueError, match="xxxx"):
        read_model(path, TINY)


def test_read_model_rejects_a_different_group_size(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=11))
    patched = path.read_bytes().replace(b'"group_size":128', b'"group_size":127', 1)
    path.write_bytes(patched)
    with pytest.raises(ValueError, match="127"):
        read_model(path, TINY)


def test_read_model_rejects_a_different_format(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=13))
    patched = path.read_bytes().replace(b'"format":1', b'"format":2', 1)
    path.write_bytes(patched)
    with pytest.raises(ValueError, match="format 2"):
        read_model(path, TINY)


def test_read_model_rejects_a_weight_dtype_that_disagrees_with_its_bits(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=14))
    patched = path.read_bytes().replace(b'"dtype":"uint4"', b'"dtype":"uint8"', 1)
    path.write_bytes(patched)
    with pytest.raises(ValueError, match="uint4"):
        read_model(path, TINY)


def test_read_model_rejects_an_embedding_stored_at_one_bit(tmp_path: Path) -> None:
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=4)
    path = tmp_path / "model.mpq"
    write_file(path, TINY, allocation, _fill(TINY, seed=12))
    patched = path.read_bytes().replace(b'"bits":4', b'"bits":1', 1)
    path.write_bytes(patched)
    with pytest.raises(ValueError, match="1-bit"):
        read_model(path, TINY)


@pytest.mark.parametrize(
    ("decoder_bits", "embedding_bits"),
    [(1, 4), (2, 4), (4, 4), (8, 8), (16, 16)],
)
def test_qwen_file_on_disk_equals_file_nbytes(
    tmp_path: Path, decoder_bits: int, embedding_bits: int
) -> None:
    allocation = uniform_allocation(QWEN_0_5B, decoder_bits, embedding_bits)
    path = tmp_path / f"qwen-{decoder_bits}-{embedding_bits}.mpq"
    written = write_file(path, QWEN_0_5B, allocation)
    expected = file_nbytes(QWEN_0_5B, allocation)
    assert written == expected
    assert path.stat().st_size == expected
    if (decoder_bits, embedding_bits) in _PUBLISHED:
        payload, whole = _PUBLISHED[(decoder_bits, embedding_bits)]
        assert payload_nbytes(QWEN_0_5B, allocation) == payload
        assert path.stat().st_size == whole
    with path.open("rb") as handle:
        prefix = handle.read(8)
        assert prefix[:4] == MAGIC
        header_len = struct.unpack_from("<I", prefix, 4)[0]
        header = json.loads(handle.read(header_len))
    listed = sum(int(entry["nbytes"]) for entry in header["tensors"])
    assert path.stat().st_size == 8 + header_len + listed
    assert listed == payload_nbytes(QWEN_0_5B, allocation)
    if decoder_bits == 16:
        # Omitted weights are holes. They read back as zeros and do not occupy the Budget.
        with path.open("rb") as handle:
            handle.seek(expected // 2)
            assert handle.read(16) == b"\x00" * 16
        # Windows exposes the logical size but no POSIX block count.
        stat = path.stat()
        if hasattr(stat, "st_blocks"):
            assert stat.st_blocks * 512 < expected // 10


def test_qwen_mixed_allocation_on_disk_equals_file_nbytes(tmp_path: Path) -> None:
    allocation = _qwen_mixed()
    path = tmp_path / "qwen-mixed.mpq"
    written = write_file(path, QWEN_0_5B, allocation)
    expected = file_nbytes(QWEN_0_5B, allocation)
    assert written == expected
    assert path.stat().st_size == expected
    with path.open("rb") as handle:
        prefix = handle.read(8)
        header_len = struct.unpack_from("<I", prefix, 4)[0]
        header = json.loads(handle.read(header_len))
    listed = sum(int(entry["nbytes"]) for entry in header["tensors"])
    assert path.stat().st_size == 8 + header_len + listed
    widths = [int(entry["bits"]) for entry in header["tensors"] if entry["role"] == "weight"]
    assert widths[0] == 4
    assert widths[1] == 8
    assert set(widths[2:]) == {2}


def test_verification_record_matches_disk(tmp_path: Path) -> None:
    tiny_uniform = []
    for decoder_bits in (1, 2, 4, 8, 16):
        for embedding_bits in (4, 8, 16):
            allocation = uniform_allocation(TINY, decoder_bits, embedding_bits)
            path = tmp_path / f"tiny-{decoder_bits}-{embedding_bits}.mpq"
            size = write_file(path, TINY, allocation, _fill(TINY, seed=20 + decoder_bits + embedding_bits))
            tiny_uniform.append(
                {
                    "decoder_bits": decoder_bits,
                    "embedding_bits": embedding_bits,
                    "file_nbytes": file_nbytes(TINY, allocation),
                    "st_size": size,
                }
            )
    mixed = Allocation(_mixed_bits(TINY))
    mixed_path = tmp_path / "tiny-mixed.mpq"
    mixed_arrays = _fill(TINY, seed=21)
    mixed_size = write_file(mixed_path, TINY, mixed, mixed_arrays)
    restored = read_model(mixed_path, TINY)
    round_trip = True
    for item in apply_allocation(TINY, mixed, mixed_arrays):
        unit = next(candidate for candidate in TINY.units() if candidate.name == item.name)
        expected = dequantize_weight((unit.out_features, unit.in_features), item.quantized)
        round_trip = round_trip and bool(np.array_equal(restored[item.name], expected))

    qwen_uniform = []
    for decoder_bits, embedding_bits in ((1, 4), (2, 4), (4, 4), (8, 8), (16, 16)):
        allocation = uniform_allocation(QWEN_0_5B, decoder_bits, embedding_bits)
        path = tmp_path / f"qwen-{decoder_bits}-{embedding_bits}.mpq"
        size = write_file(path, QWEN_0_5B, allocation)
        qwen_uniform.append(
            {
                "decoder_bits": decoder_bits,
                "embedding_bits": embedding_bits,
                "file_nbytes": file_nbytes(QWEN_0_5B, allocation),
                "payload_nbytes": payload_nbytes(QWEN_0_5B, allocation),
                "st_size": size,
            }
        )
    qwen_allocation = _qwen_mixed()
    qwen_path = tmp_path / "qwen-mixed.mpq"
    qwen_size = write_file(qwen_path, QWEN_0_5B, qwen_allocation)

    report = {
        "check": (
            "Path.stat().st_size equals file_nbytes for every legal uniform "
            "bit-width, and for a mixed Allocation, on the tiny spec and on "
            "Qwen2.5-0.5B. Omitted Qwen weights are zero-filled, which keeps "
            "the length identical to a real payload."
        ),
        "qwen_mixed": {
            "embedding_bits": 4,
            "file_nbytes": file_nbytes(QWEN_0_5B, qwen_allocation),
            "first_decoder_bits": 8,
            "other_decoder_bits": 2,
            "st_size": qwen_size,
        },
        "qwen_uniform": qwen_uniform,
        "round_trip_mixed_tiny": round_trip,
        "tiny_mixed": {
            "file_nbytes": file_nbytes(TINY, mixed),
            "st_size": mixed_size,
        },
        "tiny_uniform": tiny_uniform,
    }
    for row in tiny_uniform + qwen_uniform:
        assert row["st_size"] == row["file_nbytes"]
    assert report["tiny_mixed"]["st_size"] == report["tiny_mixed"]["file_nbytes"]
    assert report["qwen_mixed"]["st_size"] == report["qwen_mixed"]["file_nbytes"]
    assert round_trip is True
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if REPORT.exists():
        assert REPORT.read_text(encoding="utf-8") == payload
    else:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(payload, encoding="utf-8")
