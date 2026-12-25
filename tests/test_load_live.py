"""Live loader checks against the pinned Hugging Face revisions.

Unit tests in tests/test_load.py never download. This module does: the
released bfloat16 checkpoint, the first C4 English train shard, and
WikiText-2 test. ``python -m pytest`` runs both.
"""

import gc
import json
from pathlib import Path

import datasets
import numpy as np
import pytest
import torch
import transformers

from bitbudget.load import (
    CALIBRATION_SEED,
    CALIBRATION_SEQUENCES,
    C4_DATA_FILE,
    C4_DATASET,
    C4_REVISION,
    REFERENCE_ID,
    REFERENCE_REVISION,
    SEQUENCE_LENGTH,
    WIKITEXT_CONFIG,
    WIKITEXT_DATASET,
    WIKITEXT_REVISION,
    WIKITEXT_SPLIT,
    load_calibration,
    load_held_out,
    load_reference,
    load_tokenizer,
    released_checkpoint_failures,
    sequence_overlap_count,
    sha256_tokens,
    state_dict_mismatches,
    summarize_parameters,
)
from bitbudget.spec import QWEN_0_5B

pytestmark = pytest.mark.live

REPORT = Path(__file__).resolve().parents[1] / "results" / "unit1_loader_verification.json"


@pytest.fixture(scope="module")
def reference_load() -> dict[str, object]:
    first = load_reference()
    first_summary = summarize_parameters(first)
    training = first.training
    requires_grad = any(parameter.requires_grad for parameter in first.parameters())
    mismatches = state_dict_mismatches(QWEN_0_5B, first.state_dict())
    embed_ptr = first.model.embed_tokens.weight.data_ptr()
    head_ptr = first.lm_head.weight.data_ptr()
    del first
    gc.collect()
    second = load_reference()
    second_summary = summarize_parameters(second)
    del second
    gc.collect()
    return {
        "first": first_summary,
        "second": second_summary,
        "training": training,
        "requires_grad": requires_grad,
        "mismatches": mismatches,
        "embed_ptr": embed_ptr,
        "head_ptr": head_ptr,
    }


@pytest.fixture(scope="module")
def text_load() -> dict[str, object]:
    tokenizer = load_tokenizer()
    first = load_calibration(tokenizer)
    second = load_calibration(tokenizer)
    held = load_held_out(tokenizer)
    held_again = load_held_out(tokenizer)
    return {
        "tokenizer": tokenizer,
        "first": first,
        "second": second,
        "held": held,
        "held_again": held_again,
    }


def test_live_reference_is_bf16_on_cpu_and_repeats(reference_load: dict[str, object]) -> None:
    first = reference_load["first"]
    second = reference_load["second"]
    assert released_checkpoint_failures(first) == ()
    assert first.sha256 == second.sha256
    assert reference_load["training"] is False
    assert reference_load["requires_grad"] is False
    assert reference_load["mismatches"] == ()
    assert reference_load["embed_ptr"] == reference_load["head_ptr"]
    assert first.all_finite
    assert first.max_abs == 214.0
    assert first.max_abs_name == "model.layers.8.self_attn.k_proj.bias"
    assert first.numel == 494_032_768
    assert first.dtype == "bfloat16"
    assert first.device == "cpu"


def test_live_calibration_repeats_with_seed_0(text_load: dict[str, object]) -> None:
    first = text_load["first"]
    second = text_load["second"]
    assert first.input_ids.shape == (CALIBRATION_SEQUENCES, SEQUENCE_LENGTH)
    assert first.input_ids.dtype == np.int64
    assert first.seed == CALIBRATION_SEED
    assert first.sequence_length == SEQUENCE_LENGTH
    assert first.n_documents > CALIBRATION_SEQUENCES
    assert np.array_equal(first.input_ids, second.input_ids)
    assert first.documents_considered == second.documents_considered
    assert int(first.input_ids.min()) >= 0
    assert int(first.input_ids.max()) < QWEN_0_5B.vocab


def test_live_held_out_is_wikitext2_test_and_repeats(text_load: dict[str, object]) -> None:
    held = text_load["held"]
    again = text_load["held_again"]
    assert held.n_pages > 1
    assert held.input_ids.ndim == 1
    assert held.input_ids.shape[0] > SEQUENCE_LENGTH
    assert np.array_equal(held.input_ids, again.input_ids)
    preview = text_load["tokenizer"].decode(held.input_ids[:512].tolist())
    # wiki.test.raw opens on Robert Boulter. Valkyria Chronicles III is the
    # first article of the train split, so its absence marks this stream.
    assert held.n_pages == 4358
    assert "Robert Boulter" in preview
    decoded = text_load["tokenizer"].decode(held.input_ids.tolist())
    assert "Valkyria Chronicles" not in decoded


def test_live_calibration_and_held_out_have_no_shared_sequence(text_load: dict[str, object]) -> None:
    overlap = sequence_overlap_count(text_load["first"].input_ids, text_load["held"].input_ids)
    assert overlap == 0


def test_live_verification_report_is_stable(
    reference_load: dict[str, object], text_load: dict[str, object]
) -> None:
    first = text_load["first"]
    held = text_load["held"]
    reference = reference_load["first"]
    report = {
        "evidence": (
            "live Hugging Face download of the pinned revisions; "
            "tests/test_load.py uses in-memory documents and does not contact Hugging Face"
        ),
        "calibration": {
            "dataset": C4_DATASET,
            "file": C4_DATA_FILE,
            "revision": C4_REVISION,
            "documents_considered": first.documents_considered,
            "draw": (
                "numpy PCG64 seed 0 permutes documents in the first C4 English "
                "train shard; each sequence is the first 512 tokens of a document "
                "that has at least 512; the first 128 such documents are kept"
            ),
            "n_documents": first.n_documents,
            "preview": text_load["tokenizer"].decode(first.input_ids[0].tolist())[:120],
            "repeated_load_matches": bool(np.array_equal(first.input_ids, text_load["second"].input_ids)),
            "seed": first.seed,
            "sequences": CALIBRATION_SEQUENCES,
            "sequence_length": SEQUENCE_LENGTH,
            "sha256": sha256_tokens(first.input_ids),
        },
        "held_out": {
            "config": WIKITEXT_CONFIG,
            "dataset": WIKITEXT_DATASET,
            "revision": WIKITEXT_REVISION,
            "n_pages": held.n_pages,
            "n_tokens": int(held.input_ids.shape[0]),
            "preview": text_load["tokenizer"].decode(held.input_ids[:512].tolist())[:120],
            "repeated_load_matches": bool(np.array_equal(held.input_ids, text_load["held_again"].input_ids)),
            "sha256": sha256_tokens(held.input_ids),
            "split": WIKITEXT_SPLIT,
        },
        "overlap": {
            "calibration_sequences_found_in_held_out": sequence_overlap_count(
                first.input_ids, held.input_ids
            ),
            "method": "exact contiguous 512-token windows of the held-out stream",
        },
        "reference": {
            "all_finite": reference.all_finite,
            "device": reference.device,
            "dtype": reference.dtype,
            "max_abs": reference.max_abs,
            "max_abs_name": reference.max_abs_name,
            "model_id": REFERENCE_ID,
            "numel": reference.numel,
            "parameter_sha256": reference.sha256,
            "repeated_load_matches": reference.sha256 == reference_load["second"].sha256,
            "revision": REFERENCE_REVISION,
            "tied_embedding": reference_load["embed_ptr"] == reference_load["head_ptr"],
        },
        "stack": {
            "datasets": datasets.__version__.split("+", 1)[0],
            "numpy": np.__version__.split("+", 1)[0],
            "torch": torch.__version__.split("+", 1)[0],
            "transformers": transformers.__version__.split("+", 1)[0],
        },
    }
    assert report["overlap"]["calibration_sequences_found_in_held_out"] == 0
    assert report["reference"]["repeated_load_matches"] is True
    assert report["calibration"]["repeated_load_matches"] is True
    assert report["held_out"]["repeated_load_matches"] is True
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if REPORT.exists():
        assert REPORT.read_text(encoding="utf-8") == payload
    else:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(payload, encoding="utf-8")
