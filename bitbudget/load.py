"""Load the Reference checkpoint and the texts Damage is scored on.

The Reference is the released Qwen/Qwen2.5-0.5B-Instruct checkpoint in
bfloat16 on CPU (ADR-0010). Calibration text is 128 sequences of 512
tokens from C4 English, shuffled with seed 0 (ADR-0014). The population
of that shuffle is the first English train shard,
``en/c4-train.00000-of-01024.json.gz``. Held-out text is WikiText-2
test. Damage is never measured on the calibration text.
"""

import gzip
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
import torch
from datasets import load_dataset
from datasets.utils.tqdm import disable_progress_bars as disable_dataset_progress_bars
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars
from transformers import AutoModelForCausalLM, AutoTokenizer

from bitbudget.spec import QWEN_0_5B, ModelSpec

REFERENCE_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REFERENCE_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
REFERENCE_NUMEL = 494_032_768
MAX_ABS_NAME = "model.layers.8.self_attn.k_proj.bias"
MAX_ABS_VALUE = 214.0

C4_DATASET = "allenai/c4"
C4_DATA_FILE = "en/c4-train.00000-of-01024.json.gz"
C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_SPLIT = "train"
CALIBRATION_SEQUENCES = 128
SEQUENCE_LENGTH = 512
CALIBRATION_SEED = 0

WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_SPLIT = "test"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"

_HASH_PRIME = np.uint64(1315423911)


class TextTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Token ids for one document, without added special tokens."""


class Shaped(Protocol):
    @property
    def shape(self) -> tuple[int, ...]:
        """Tensor shape."""


@dataclass(frozen=True)
class CalibrationText:
    """Sequences drawn from C4 English."""

    input_ids: np.ndarray
    n_documents: int
    documents_considered: int
    seed: int
    sequence_length: int


@dataclass(frozen=True)
class HeldOutText:
    """WikiText-2 test as one token stream."""

    input_ids: np.ndarray
    n_pages: int


@dataclass(frozen=True)
class ParameterSummary:
    """Facts read off a checkpoint's parameters."""

    numel: int
    dtype: str
    device: str
    all_finite: bool
    max_abs: float
    max_abs_name: str
    sha256: str
    tied_names: tuple[str, ...]


def calibration_sequences(
    documents: Sequence[str],
    tokenizer: TextTokenizer,
    *,
    n_sequences: int = CALIBRATION_SEQUENCES,
    sequence_length: int = SEQUENCE_LENGTH,
    seed: int = CALIBRATION_SEED,
) -> CalibrationText:
    """Shuffle documents with `seed` and keep leading windows.

    The permutation is ``numpy.random.default_rng(seed)`` over the
    documents in the order they are given. A document contributes at
    most one sequence: its first ``sequence_length`` tokens, and only
    when it has at least that many. Shorter documents are skipped.
    """

    order = np.random.default_rng(seed).permutation(len(documents))
    rows: list[list[int]] = []
    considered = 0
    for index in order:
        considered += 1
        token_ids = list(tokenizer.encode(documents[int(index)], add_special_tokens=False))
        if len(token_ids) < sequence_length:
            continue
        rows.append(token_ids[:sequence_length])
        if len(rows) == n_sequences:
            break
    if len(rows) != n_sequences:
        raise ValueError(
            f"need {n_sequences} sequences of {sequence_length} tokens, found {len(rows)}"
        )
    return CalibrationText(
        input_ids=np.asarray(rows, dtype=np.int64),
        n_documents=len(documents),
        documents_considered=considered,
        seed=seed,
        sequence_length=sequence_length,
    )


def held_out_token_ids(pages: Sequence[str], tokenizer: TextTokenizer) -> HeldOutText:
    """Join WikiText-2 pages with a blank line and tokenize them."""

    token_ids = list(tokenizer.encode("\n\n".join(pages), add_special_tokens=False))
    return HeldOutText(input_ids=np.asarray(token_ids, dtype=np.int64), n_pages=len(pages))


def sha256_tokens(array: np.ndarray) -> str:
    """SHA-256 of the array as contiguous little-endian int64 bytes."""

    payload = np.ascontiguousarray(array, dtype="<i8").tobytes()
    return hashlib.sha256(payload).hexdigest()


def sequence_overlap_count(calibration: np.ndarray, held_out: np.ndarray) -> int:
    """How many calibration sequences occur in the held-out token stream.

    A hit is an exact contiguous window. A 64-bit hash only decides which
    windows are compared; the count is exact matches.
    """

    calibration = np.ascontiguousarray(calibration)
    held_out = np.ascontiguousarray(held_out)
    if calibration.ndim != 2:
        raise ValueError("calibration is a matrix of sequences")
    if held_out.ndim != 1:
        raise ValueError("held-out text is one token stream")
    calibration = calibration.astype(np.int64, copy=False)
    held_out = held_out.astype(np.int64, copy=False)
    sequence_length = calibration.shape[1]
    if calibration.shape[0] == 0 or len(held_out) < sequence_length:
        return 0
    windows = np.lib.stride_tricks.sliding_window_view(held_out, sequence_length)
    window_hash = _row_hash(windows)
    present = set(window_hash.tolist())
    count = 0
    for row, digest in zip(calibration, _row_hash(calibration), strict=True):
        if int(digest) not in present:
            continue
        for offset in np.nonzero(window_hash == digest)[0]:
            if np.array_equal(windows[int(offset)], row):
                count += 1
                break
    return count


def summarize_parameters(model: torch.nn.Module) -> ParameterSummary:
    """Hash parameter bytes, counting storage that is tied under two names once.

    Names come from ``state_dict`` and are kept when they are parameters.
    A buffer is left out. Entries are sorted by name. The first name of a
    shared storage contributes its raw bytes; every later name is recorded
    as tied and contributes the marker ``tied``.
    """

    parameter_ptrs = {parameter.data_ptr() for parameter in model.parameters()}
    if not parameter_ptrs:
        raise ValueError("model has no parameters")
    entries: list[tuple[str, torch.Tensor]] = []
    for name, tensor in model.state_dict().items():
        if tensor.data_ptr() in parameter_ptrs:
            entries.append((name, tensor.detach()))
    entries.sort(key=lambda item: item[0])

    digest = hashlib.sha256()
    seen: set[int] = set()
    tied: list[str] = []
    numel = 0
    dtypes: set[str] = set()
    devices: set[str] = set()
    all_finite = True
    max_abs = float("-inf")
    max_abs_name = ""
    counted: set[int] = set()
    for name, tensor in entries:
        dtypes.add(str(tensor.dtype).removeprefix("torch."))
        devices.add(tensor.device.type)
        finite = torch.isfinite(tensor)
        all_finite = all_finite and bool(finite.all())
        pointer = tensor.data_ptr()
        if pointer not in counted and bool(finite.any()):
            value = float(tensor.abs()[finite].max().float())
            if value > max_abs:
                max_abs = value
                max_abs_name = name
        if pointer not in counted:
            counted.add(pointer)
            numel += int(tensor.numel())
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        if pointer in seen:
            digest.update(b"tied")
            tied.append(name)
        else:
            digest.update(raw)
            seen.add(pointer)
    if max_abs_name == "":
        max_abs = float("nan")
    dtype = next(iter(dtypes)) if len(dtypes) == 1 else "mixed"
    device = next(iter(devices)) if len(devices) == 1 else "mixed"
    return ParameterSummary(
        numel=numel,
        dtype=dtype,
        device=device,
        all_finite=all_finite,
        max_abs=max_abs,
        max_abs_name=max_abs_name,
        sha256=digest.hexdigest(),
        tied_names=tuple(tied),
    )


def released_checkpoint_failures(summary: ParameterSummary) -> tuple[str, ...]:
    """ADR-0010 facts that this summary does not meet."""

    failures: list[str] = []
    if summary.numel != REFERENCE_NUMEL:
        failures.append(f"parameter count is {summary.numel}, expected {REFERENCE_NUMEL}")
    if summary.dtype != "bfloat16":
        failures.append(f"dtype is {summary.dtype}, expected bfloat16")
    if summary.device != "cpu":
        failures.append(f"device is {summary.device}, expected cpu")
    if not summary.all_finite:
        failures.append("checkpoint contains a non-finite value")
    if summary.max_abs != MAX_ABS_VALUE or summary.max_abs_name != MAX_ABS_NAME:
        failures.append(
            f"largest absolute value is {summary.max_abs} on {summary.max_abs_name}, "
            f"expected {MAX_ABS_VALUE} on {MAX_ABS_NAME}"
        )
    return tuple(failures)


def state_dict_mismatches(spec: ModelSpec, tensors: Mapping[str, Shaped]) -> tuple[str, ...]:
    """Names in `spec` that are missing or the wrong shape."""

    mismatches: list[str] = []
    for unit in spec.units():
        expected = (unit.out_features, unit.in_features)
        mismatches.extend(_shape_mismatch(tensors, unit.name, expected))
    for fixed in spec.fixed_tensors():
        mismatches.extend(_shape_mismatch(tensors, fixed.name, (fixed.numel,)))
    return tuple(mismatches)


def _shape_mismatch(
    tensors: Mapping[str, Shaped], name: str, expected: tuple[int, ...]
) -> tuple[str, ...]:
    if name not in tensors:
        return (f"{name} is missing",)
    shape = tuple(tensors[name].shape)
    if shape != expected:
        return (f"{name} has shape {shape}, expected {expected}",)
    return ()


def _row_hash(rows: np.ndarray) -> np.ndarray:
    accumulator = np.zeros(rows.shape[0], dtype=np.uint64)
    for column in range(rows.shape[1]):
        accumulator = accumulator * _HASH_PRIME + rows[:, column].astype(np.uint64, copy=False)
    return accumulator


class _IndexedTexts:
    """Random access to length-prefixed UTF-8 documents on disk."""

    def __init__(self, path: Path, offsets: np.ndarray) -> None:
        self._offsets = offsets
        self._file = path.open("rb")

    def __len__(self) -> int:
        return int(self._offsets.shape[0])

    def __getitem__(self, index: int) -> str:
        self._file.seek(int(self._offsets[index]))
        header = self._file.read(4)
        if len(header) != 4:
            raise ValueError("C4 index points past the end of the cache")
        size = struct.unpack("<I", header)[0]
        payload = self._file.read(size)
        if len(payload) != size:
            raise ValueError("C4 cache record is truncated")
        return payload.decode("utf-8")

    def close(self) -> None:
        self._file.close()


def _quiet_downloads() -> None:
    disable_progress_bars()
    disable_dataset_progress_bars()


def _c4_cache_dir() -> Path:
    return Path.home() / ".cache" / "bitbudget" / "c4" / C4_REVISION


def _open_c4_texts() -> _IndexedTexts:
    """Documents of the first C4 English train shard, in file order.

    The gzip is unpacked once into the user cache. Later calls read that
    cache, so a repeated load shuffles the same documents.
    """

    _quiet_downloads()
    root = _c4_cache_dir()
    data_path = root / "texts.bin"
    offset_path = root / "offsets.npy"
    ready = root / "ready"
    if ready.is_file() and data_path.is_file() and offset_path.is_file():
        return _IndexedTexts(data_path, np.load(offset_path))
    root.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(
        repo_id=C4_DATASET,
        filename=C4_DATA_FILE,
        repo_type="dataset",
        revision=C4_REVISION,
    )
    partial = root / "texts.bin.partial"
    offsets: list[int] = []
    with gzip.open(archive, "rt", encoding="utf-8") as source, partial.open("wb") as sink:
        for line in source:
            if not line.strip():
                continue
            text = json.loads(line)["text"]
            if not isinstance(text, str):
                raise ValueError("C4 document has no text")
            encoded = text.encode("utf-8")
            if len(encoded) > 0xFFFFFFFF:
                raise ValueError("C4 document does not fit in a 32-bit length")
            offsets.append(sink.tell())
            sink.write(struct.pack("<I", len(encoded)))
            sink.write(encoded)
    if not offsets:
        raise ValueError("C4 shard is empty")
    np.save(offset_path, np.asarray(offsets, dtype=np.int64))
    partial.replace(data_path)
    ready.write_text("ok\n", encoding="utf-8")
    return _IndexedTexts(data_path, np.load(offset_path))


def load_tokenizer():
    """Tokenizer packed with the released checkpoint."""

    _quiet_downloads()
    return AutoTokenizer.from_pretrained(REFERENCE_ID, revision=REFERENCE_REVISION)


def load_reference() -> torch.nn.Module:
    """Released bfloat16 checkpoint on CPU, checked against ADR-0010."""

    _quiet_downloads()
    model = AutoModelForCausalLM.from_pretrained(
        REFERENCE_ID,
        revision=REFERENCE_REVISION,
        dtype=torch.bfloat16,
        use_safetensors=True,
    )
    model.eval()
    model.requires_grad_(False)
    if model.model.embed_tokens.weight.data_ptr() != model.lm_head.weight.data_ptr():
        raise ValueError("embedding and output projection are not tied")
    summary = summarize_parameters(model)
    failures = released_checkpoint_failures(summary)
    if failures:
        raise ValueError("released checkpoint failed ADR-0010 checks: " + "; ".join(failures))
    mismatches = state_dict_mismatches(QWEN_0_5B, model.state_dict())
    if mismatches:
        raise ValueError("released checkpoint does not match the spec: " + "; ".join(mismatches))
    return model


def load_calibration(tokenizer: TextTokenizer | None = None) -> CalibrationText:
    """128 sequences of 512 tokens from C4 English, shuffled with seed 0.

    Documents in the first English train shard are permuted with
    ``numpy.random.default_rng(0)``. Each kept sequence is the first 512
    tokens of a document that has at least 512. A document contributes
    one sequence.
    """

    if tokenizer is None:
        tokenizer = load_tokenizer()
    texts = _open_c4_texts()
    try:
        return calibration_sequences(texts, tokenizer)
    finally:
        texts.close()


def load_held_out(tokenizer: TextTokenizer | None = None) -> HeldOutText:
    """WikiText-2 test, joined with a blank line between pages."""

    if tokenizer is None:
        tokenizer = load_tokenizer()
    _quiet_downloads()
    dataset = load_dataset(
        WIKITEXT_DATASET,
        WIKITEXT_CONFIG,
        split=WIKITEXT_SPLIT,
        revision=WIKITEXT_REVISION,
    )
    pages = [str(page) for page in dataset["text"]]
    return held_out_token_ids(pages, tokenizer)
