"""Score uniform round-to-nearest rungs and llama.cpp k-quants.

WikiText-2 perplexity uses the llama-perplexity default window: context 512,
and the second half of each non-overlapping chunk. ``file_nbytes`` is
``Path.stat().st_size`` of the serialized file, which is the Budget.
``--dry-run`` writes the same schema without a checkpoint or those binaries.
"""

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mpq.serialize as serialize
from mpq.load import load_held_out, load_reference
from mpq.quantize import dequantize_weight, quantize_weight
from mpq.report import (
    CONTEXT_LENGTH,
    KQUANT_TYPES,
    SCHEMA,
    UNIFORM_RUNGS,
    baseline_record,
    dry_run_document,
    dumps,
    kquant_method,
    parameter_count,
    parse_llama_perplexity,
    scored_tokens_per_chunk,
    uniform_method,
    validate_baselines,
)
from mpq.serialize import MAGIC, file_nbytes
from mpq.sizes import weight_payload_nbytes
from mpq.spec import QWEN_0_5B, Allocation, ModelSpec, uniform_allocation


def write_serialized_file(path: Path, spec: ModelSpec, allocation: Allocation) -> int:
    """Write the Allocation and return ``Path.stat().st_size``.

    A missing weight is zero-filled. That file is the same length as one
    that carries a real payload, and that length is the Budget.
    """

    expected = file_nbytes(spec, allocation)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = getattr(serialize, "write_file", None)
    if writer is not None:
        written = int(writer(path, spec, allocation))
    else:
        written = _stream_zero_file(path, spec, allocation)
    size = path.stat().st_size
    if written != expected or size != expected:
        raise RuntimeError(
            f"{path} is {size} bytes on disk and the writer returned {written}; file_nbytes is {expected}"
        )
    return size


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.validate is not None and not args.dry_run:
        return _validate_path(args.validate)
    document = dry_run_document() if args.dry_run else measure(args)
    try:
        validate_baselines(document)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(dumps(document), encoding="utf-8")
    return 0


def measure(args: argparse.Namespace) -> dict[str, object]:
    """Uniform rungs from the Reference, and k-quants when llama.cpp is installed."""

    spec = QWEN_0_5B
    count = parameter_count(spec)
    work = args.work_dir if args.work_dir is not None else Path(tempfile.mkdtemp(prefix="mpq-baselines-"))
    work.mkdir(parents=True, exist_ok=True)
    model, token_ids, load_error = _load_reference_text()
    saved = None
    if model is not None:
        saved = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    records: list[dict[str, object]] = []
    for decoder_bits, embedding_bits in UNIFORM_RUNGS:
        records.append(
            _uniform_record(
                args,
                spec,
                count,
                work,
                decoder_bits,
                embedding_bits,
                model,
                saved,
                token_ids,
                load_error,
            )
        )
    quantize_bin, perplexity_bin = _llama_bins()
    for name in KQUANT_TYPES:
        records.append(_kquant_record(args, count, work, name, quantize_bin, perplexity_bin))
    return {
        "context_length": args.context_length,
        "dry_run": False,
        "model": spec.name,
        "n_parameters": count,
        "records": records,
        "schema": SCHEMA,
    }


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "baselines.json")
    parser.add_argument("--dry-run", action="store_true", help="Write a schema-valid file and do not measure.")
    parser.add_argument("--validate", type=Path, help="Check a baselines JSON file and do not measure.")
    parser.add_argument("--gguf", type=Path, help="Unquantized GGUF passed to llama-quantize.")
    parser.add_argument("--wikitext", type=Path, help="WikiText-2 raw test file for llama-perplexity.")
    parser.add_argument("--work-dir", type=Path, help="Directory for serialized files and GGUFs.")
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--keep", action="store_true", help="Keep serialized uniform files after stat.")
    return parser.parse_args(argv)


def _validate_path(path: Path) -> int:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        validate_baselines(document)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _uniform_record(
    args: argparse.Namespace,
    spec: ModelSpec,
    count: int,
    work: Path,
    decoder_bits: int,
    embedding_bits: int,
    model: torch.nn.Module | None,
    saved: dict[str, torch.Tensor] | None,
    token_ids: np.ndarray | None,
    load_error: BaseException | None,
) -> dict[str, object]:
    method = uniform_method(decoder_bits, embedding_bits)
    allocation = uniform_allocation(spec, decoder_bits, embedding_bits)
    path = work / f"{method}.mpq"
    try:
        size = write_serialized_file(path, spec, allocation)
    except (OSError, RuntimeError, ValueError) as exc:
        return baseline_record(method, None, None, None, None, _short(f"{method} file was not written: {exc}"), count)
    finally:
        if not args.keep:
            path.unlink(missing_ok=True)
    perplexity = None
    nll = None
    tokens = None
    scored = (
        f"decoder {decoder_bits}, Embedding {embedding_bits}; "
        f"file_nbytes is Path.stat().st_size of the serialized file"
    )
    if model is None or token_ids is None or saved is None:
        reason = "the Reference was not loaded" if load_error is None else str(load_error)
        return baseline_record(method, size, None, None, None, _short(f"{scored}; perplexity was not measured: {reason}"), count)
    try:
        _apply_allocation(model, spec, allocation)
        perplexity, nll, tokens = score_wikitext(model, token_ids, args.context_length, args.max_chunks)
    except (RuntimeError, ValueError) as exc:
        return baseline_record(method, size, None, None, None, _short(f"{scored}; perplexity was not measured: {exc}"), count)
    finally:
        _restore(model, saved)
    window = scored_tokens_per_chunk(args.context_length)
    notes = (
        f"uniform round-to-nearest {scored}; WikiText-2 perplexity uses context {args.context_length} "
        f"and the second-half window ({window} predictions per chunk)"
    )
    if args.max_chunks is not None:
        notes += f"; only the first {args.max_chunks} chunks were scored"
    return baseline_record(method, size, perplexity, nll, tokens, notes, count)


def _kquant_record(
    args: argparse.Namespace,
    count: int,
    work: Path,
    name: str,
    quantize_bin: str | None,
    perplexity_bin: str | None,
) -> dict[str, object]:
    method = kquant_method(name)
    if quantize_bin is None or perplexity_bin is None:
        missing = "llama-quantize" if quantize_bin is None else "llama-perplexity"
        return baseline_record(
            method,
            None,
            None,
            None,
            None,
            f"{missing} is not on PATH, so {name} was not quantized or scored.",
            count,
        )
    if args.gguf is None:
        return baseline_record(method, None, None, None, None, f"pass --gguf to quantize {name}.", count)
    if args.wikitext is None:
        return baseline_record(
            method,
            None,
            None,
            None,
            None,
            f"pass --wikitext with the WikiText-2 raw test file to score {name}.",
            count,
        )
    output = work / f"{name}.gguf"
    try:
        _run([quantize_bin, str(args.gguf), str(output), name])
    except (OSError, subprocess.CalledProcessError) as exc:
        return baseline_record(method, None, None, None, None, _short(f"{name} was not quantized: {_process_error(exc)}"), count)
    size = output.stat().st_size
    command = [perplexity_bin, "-m", str(output), "-f", str(args.wikitext), "-c", str(args.context_length)]
    if args.max_chunks is not None:
        command.extend(["--chunks", str(args.max_chunks)])
    try:
        proc = _run(command)
        parsed = parse_llama_perplexity(proc.stdout + "\n" + proc.stderr)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        return baseline_record(
            method,
            size,
            None,
            None,
            None,
            _short(f"file_nbytes is Path.stat().st_size of {output.name}; perplexity was not measured: {_process_error(exc)}"),
            count,
        )
    notes = f"{parsed['notes']} file_nbytes is Path.stat().st_size of {output.name}."
    return baseline_record(
        method,
        size,
        parsed["wikitext2_ppl"],
        parsed["nll"],
        parsed["tokens"],
        notes,
        count,
    )


def score_wikitext(
    model: torch.nn.Module,
    input_ids: np.ndarray,
    context_length: int,
    max_chunks: int | None,
) -> tuple[float, float, int]:
    """Return perplexity, total NLL, and the number of scored tokens.

    The window matches llama-perplexity's default: non-overlapping chunks,
    with the negative log likelihood taken on the second half of each chunk.
    """

    per_chunk = scored_tokens_per_chunk(context_length)
    n_chunks = len(input_ids) // context_length
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks < 1:
        raise ValueError("WikiText-2 test is shorter than one context window")
    first = context_length // 2
    total = 0.0
    count = 0
    device = next(model.parameters()).device
    for index in range(n_chunks):
        start = index * context_length
        chunk = np.ascontiguousarray(input_ids[start : start + context_length])
        tokens = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = model(tokens).logits
        chosen = logits[0, first : context_length - 1, :].float()
        target = tokens[0, first + 1 : context_length]
        gathered = F.log_softmax(chosen, dim=-1).gather(1, target.unsqueeze(1)).squeeze(1)
        total += float((-gathered).sum().item())
        count += int(target.shape[0])
    if count != n_chunks * per_chunk:
        raise RuntimeError("scored token count disagrees with the llama.cpp window")
    return math.exp(total / count), total, count


def _apply_allocation(model: torch.nn.Module, spec: ModelSpec, allocation: Allocation) -> None:
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for unit in spec.units():
            parameter = parameters[unit.name]
            weight = parameter.detach().float().cpu().numpy()
            restored = dequantize_weight(
                (unit.out_features, unit.in_features),
                quantize_weight(weight, allocation.bit_width(unit)),
            )
            parameter.copy_(torch.from_numpy(np.ascontiguousarray(restored)).to(dtype=parameter.dtype))


def _restore(model: torch.nn.Module, saved: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(saved[name])


def _load_reference_text() -> tuple[torch.nn.Module | None, np.ndarray | None, BaseException | None]:
    try:
        model = load_reference()
        held_out = load_held_out()
    except Exception as exc:
        return None, None, exc
    return model, held_out.input_ids, None


def _llama_bins() -> tuple[str | None, str | None]:
    quantize_bin = shutil.which("llama-quantize") or shutil.which("quantize")
    perplexity_bin = shutil.which("llama-perplexity") or shutil.which("perplexity")
    return quantize_bin, perplexity_bin


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, capture_output=True, text=True)


def _process_error(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        return exc.stderr or exc.stdout or str(exc)
    return str(exc)


def _short(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) > 400:
        return flat[:400] + "..."
    return flat


def _stream_zero_file(path: Path, spec: ModelSpec, allocation: Allocation) -> int:
    """Stream a zero payload under the serializer's header.

    ``build_file`` holds the whole Budget in memory. The fp16 file is about
    a gigabyte, so only the header is built and the payload is written as
    zeros. ``_header_bytes`` is that header.
    """

    header_bytes = getattr(serialize, "_header_bytes", None)
    if header_bytes is None:
        blob = serialize.build_file(spec, allocation)
        path.write_bytes(blob)
        return len(blob)
    header = header_bytes(spec, allocation)
    written = 0
    with path.open("wb") as handle:
        written += handle.write(MAGIC)
        written += handle.write(struct.pack("<I", len(header)))
        written += handle.write(header)
        for unit in spec.units():
            written += _write_zeros(handle, weight_payload_nbytes(unit, allocation.bit_width(unit)))
        for tensor in spec.fixed_tensors():
            written += _write_zeros(handle, tensor.numel * 2)
    return written


def _write_zeros(handle, nbytes: int) -> int:
    chunk = b"\x00" * (1 << 20)
    remaining = nbytes
    while remaining:
        piece = chunk if remaining >= len(chunk) else chunk[:remaining]
        handle.write(piece)
        remaining -= len(piece)
    return nbytes


if __name__ == "__main__":
    sys.exit(main())
