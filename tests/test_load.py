"""Offline tests for the Reference, calibration text, and held-out text.

These tests build documents and modules in memory. They do not contact
Hugging Face. Live downloads are in tests/test_load_live.py.
"""

import hashlib

import numpy as np
import pytest
import torch

from bitbudget.load import (
    CALIBRATION_SEED,
    CALIBRATION_SEQUENCES,
    C4_DATA_FILE,
    C4_DATASET,
    C4_REVISION,
    MAX_ABS_NAME,
    MAX_ABS_VALUE,
    REFERENCE_ID,
    REFERENCE_NUMEL,
    REFERENCE_REVISION,
    SEQUENCE_LENGTH,
    WIKITEXT_CONFIG,
    WIKITEXT_DATASET,
    WIKITEXT_REVISION,
    WIKITEXT_SPLIT,
    CalibrationText,
    HeldOutText,
    ParameterSummary,
    calibration_sequences,
    held_out_token_ids,
    released_checkpoint_failures,
    sequence_overlap_count,
    sha256_tokens,
    state_dict_mismatches,
    summarize_parameters,
)
from bitbudget.spec import ModelSpec, QWEN_0_5B


class _Chars:
    """One Unicode code point per token, and no special tokens."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise AssertionError("text is encoded without special tokens")
        return [ord(char) for char in text]


def _documents() -> list[str]:
    documents = []
    for index in range(40):
        if index % 5 == 0:
            documents.append("short")
        else:
            documents.append(chr(index + 1) + ("a" * 20))
    return documents


def test_pinned_sources_match_adr_0010_and_0014() -> None:
    assert REFERENCE_ID == "Qwen/Qwen2.5-0.5B-Instruct"
    assert REFERENCE_REVISION == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert C4_DATASET == "allenai/c4"
    assert C4_DATA_FILE == "en/c4-train.00000-of-01024.json.gz"
    assert C4_REVISION == "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
    assert CALIBRATION_SEQUENCES == 128
    assert SEQUENCE_LENGTH == 512
    assert CALIBRATION_SEED == 0
    assert WIKITEXT_DATASET == "Salesforce/wikitext"
    assert WIKITEXT_CONFIG == "wikitext-2-raw-v1"
    assert WIKITEXT_SPLIT == "test"
    assert WIKITEXT_REVISION == "b08601e04326c79dfdd32d625aee71d232d685c3"
    assert MAX_ABS_NAME == "model.layers.8.self_attn.k_proj.bias"
    assert MAX_ABS_VALUE == 214.0


def test_reference_numel_matches_the_spec() -> None:
    weight = sum(unit.n_weights for unit in QWEN_0_5B.units())
    fixed = sum(tensor.numel for tensor in QWEN_0_5B.fixed_tensors())
    assert weight + fixed == REFERENCE_NUMEL
    assert REFERENCE_NUMEL == 494_032_768


def test_calibration_sequences_repeat_for_the_same_seed() -> None:
    documents = _documents()
    first = calibration_sequences(documents, _Chars(), n_sequences=6, sequence_length=8, seed=0)
    second = calibration_sequences(documents, _Chars(), n_sequences=6, sequence_length=8, seed=0)
    assert isinstance(first, CalibrationText)
    assert first.input_ids.shape == (6, 8)
    assert first.input_ids.dtype == np.int64
    assert first.n_documents == len(documents)
    assert first.seed == 0
    assert first.sequence_length == 8
    assert np.array_equal(first.input_ids, second.input_ids)
    assert first.documents_considered == second.documents_considered


def test_calibration_sequences_follow_the_seed_permutation() -> None:
    documents = _documents()
    batch = calibration_sequences(documents, _Chars(), n_sequences=6, sequence_length=8, seed=0)
    expected_ids: list[int] = []
    considered = 0
    for index in np.random.default_rng(0).permutation(len(documents)):
        considered += 1
        if index % 5 == 0:
            continue
        expected_ids.append(int(index) + 1)
        if len(expected_ids) == 6:
            break
    assert batch.input_ids[:, 0].tolist() == expected_ids
    assert np.all(batch.input_ids[:, 1:] == ord("a"))
    assert batch.documents_considered == considered


def test_a_different_seed_selects_a_different_order() -> None:
    documents = _documents()
    seed_0 = calibration_sequences(documents, _Chars(), n_sequences=6, sequence_length=8, seed=0)
    seed_1 = calibration_sequences(documents, _Chars(), n_sequences=6, sequence_length=8, seed=1)
    assert not np.array_equal(seed_0.input_ids, seed_1.input_ids)


def test_one_document_contributes_its_leading_window_only() -> None:
    long = "b" * 40
    with pytest.raises(ValueError):
        calibration_sequences([long], _Chars(), n_sequences=2, sequence_length=8, seed=0)
    batch = calibration_sequences([long, "c" * 40], _Chars(), n_sequences=2, sequence_length=8, seed=0)
    assert batch.input_ids.shape == (2, 8)
    assert set(batch.input_ids[:, 0].tolist()) == {ord("b"), ord("c")}


def test_calibration_refuses_a_corpus_that_is_too_small() -> None:
    with pytest.raises(ValueError):
        calibration_sequences(["ab", "cd"], _Chars(), n_sequences=1, sequence_length=8, seed=0)


def test_held_out_joins_pages_with_a_blank_line() -> None:
    first = held_out_token_ids(["ab", "c"], _Chars())
    second = held_out_token_ids(["ab", "c"], _Chars())
    assert isinstance(first, HeldOutText)
    assert first.n_pages == 2
    assert np.array_equal(first.input_ids, np.array([ord(char) for char in "ab\n\nc"], dtype=np.int64))
    assert np.array_equal(first.input_ids, second.input_ids)


def test_token_hash_is_sha256_of_little_endian_int64() -> None:
    array = np.array([[1, 2], [3, 4]], dtype=np.int64)
    digest = hashlib.sha256(np.ascontiguousarray(array, dtype="<i8").tobytes()).hexdigest()
    assert sha256_tokens(array) == digest
    swapped = np.array([[3, 4], [1, 2]], dtype=np.int64)
    assert sha256_tokens(swapped) != digest


def test_overlap_is_zero_until_a_sequence_occurs_in_held_out() -> None:
    calibration = np.array(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
        ],
        dtype=np.int64,
    )
    disjoint = np.arange(30, dtype=np.int64) + 100
    assert sequence_overlap_count(calibration, disjoint) == 0
    planted = np.concatenate([np.array([9, 9], dtype=np.int64), calibration[1], calibration[0]])
    assert sequence_overlap_count(calibration, planted) == 2
    one_row = np.concatenate([np.zeros(3, dtype=np.int64), calibration[0]])
    assert sequence_overlap_count(calibration, one_row) == 1


def test_overlap_ignores_a_window_that_differs_by_one_token() -> None:
    calibration = np.zeros((1, 8), dtype=np.int64)
    held_out = np.zeros(8, dtype=np.int64)
    held_out[-1] = 1
    assert sequence_overlap_count(calibration, held_out) == 0
    assert sequence_overlap_count(calibration, np.zeros(3, dtype=np.int64)) == 0


def test_overlap_rejects_a_calibration_vector() -> None:
    with pytest.raises(ValueError):
        sequence_overlap_count(np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError):
        sequence_overlap_count(np.zeros((1, 4), dtype=np.int64), np.zeros((1, 4), dtype=np.int64))


def _bias_module(value: float, other: float = 1.0) -> torch.nn.Module:
    root = torch.nn.Module()
    inner = torch.nn.Module()
    layers = torch.nn.ModuleList()
    for index in range(9):
        block = torch.nn.Module()
        attention = torch.nn.Module()
        projection = torch.nn.Module()
        fill = value if index == 8 else other
        projection.bias = torch.nn.Parameter(torch.tensor([fill, -2.0], dtype=torch.bfloat16))
        attention.k_proj = projection
        block.self_attn = attention
        layers.append(block)
    inner.layers = layers
    root.model = inner
    return root


def test_parameter_summary_names_the_largest_value_and_repeats() -> None:
    model = _bias_module(214.0)
    first = summarize_parameters(model)
    second = summarize_parameters(model)
    assert isinstance(first, ParameterSummary)
    assert first.dtype == "bfloat16"
    assert first.device == "cpu"
    assert first.all_finite
    assert first.max_abs == 214.0
    assert first.max_abs_name == MAX_ABS_NAME
    assert first.numel == 9 * 2
    assert first.sha256 == second.sha256
    assert first.tied_names == ()


def test_parameter_hash_covers_sorted_names_and_raw_bytes() -> None:
    weight = torch.nn.Parameter(torch.tensor([1.0, -4.0], dtype=torch.bfloat16))
    module = torch.nn.Module()
    module.weight = weight
    summary = summarize_parameters(module)
    digest = hashlib.sha256()
    digest.update(b"weight\0")
    raw = weight.detach().contiguous().view(torch.uint8).numpy().tobytes()
    digest.update(raw)
    assert summary.sha256 == digest.hexdigest()


def test_parameter_summary_counts_tied_storage_once() -> None:
    module = torch.nn.Module()
    module.embed = torch.nn.Embedding(1, 4)
    module.head = torch.nn.Linear(4, 1, bias=False)
    weight = torch.nn.Parameter(torch.arange(4, dtype=torch.bfloat16).reshape(1, 4))
    module.embed.weight = weight
    module.head.weight = weight
    summary = summarize_parameters(module)
    assert summary.numel == 4
    assert summary.tied_names == ("head.weight",)
    digest = hashlib.sha256()
    digest.update(b"embed.weight\0")
    digest.update(weight.detach().contiguous().view(torch.uint8).numpy().tobytes())
    digest.update(b"head.weight\0tied")
    assert summary.sha256 == digest.hexdigest()


def test_parameter_summary_flags_non_finite_values() -> None:
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.tensor([1.0, float("inf")], dtype=torch.bfloat16))
    summary = summarize_parameters(module)
    assert not summary.all_finite
    assert summary.max_abs == 1.0


def test_released_checkpoint_check_requires_the_adr_0010_facts() -> None:
    good = ParameterSummary(
        numel=REFERENCE_NUMEL,
        dtype="bfloat16",
        device="cpu",
        all_finite=True,
        max_abs=MAX_ABS_VALUE,
        max_abs_name=MAX_ABS_NAME,
        sha256="abc",
        tied_names=(),
    )
    assert released_checkpoint_failures(good) == ()
    bad = ParameterSummary(
        numel=1,
        dtype="float32",
        device="cuda",
        all_finite=False,
        max_abs=1.0,
        max_abs_name="other",
        sha256="abc",
        tied_names=(),
    )
    failures = released_checkpoint_failures(bad)
    assert len(failures) == 5


def test_state_dict_check_names_a_missing_or_misshapen_tensor() -> None:
    spec = ModelSpec(name="tiny", n_layers=1, hidden=4, intermediate=8, vocab=6, kv_out=2)
    tensors: dict[str, torch.Tensor] = {}
    for unit in spec.units():
        tensors[unit.name] = torch.zeros(unit.out_features, unit.in_features)
    for fixed in spec.fixed_tensors():
        tensors[fixed.name] = torch.zeros(fixed.numel)
    assert state_dict_mismatches(spec, tensors) == ()
    wrong = dict(tensors)
    wrong["model.embed_tokens.weight"] = torch.zeros(3, 3)
    del wrong["model.norm.weight"]
    mismatches = state_dict_mismatches(spec, wrong)
    assert "model.embed_tokens.weight" in " ".join(mismatches)
    assert "model.norm.weight" in " ".join(mismatches)
