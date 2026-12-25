"""Per-unit KL damage, the layer-output proxy, and the additivity check.

Unit damage is the mean per-token KL from the Reference when one Unit is
round-to-nearest and every other Unit stays at Reference precision. A 16-bit
width is the fp16 cast of the Reference. The proxy is the squared error of
the same Unit's outputs; its inputs are the Reference's. The additivity check
asks whether the sum of those Unit damages tracks the joint KL of a mixed
Allocation.
"""

import gc
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from bitbudget.apply import apply_allocation
from bitbudget.load import sha256_tokens
from bitbudget.quantize import dequantize_weight
from bitbudget.serialize import file_nbytes
from bitbudget.spec import Allocation, ModelSpec, Unit

_KL_TEXT = "mean per-token D_KL(p_ref || p_q) in fp32"
_PROXY_TEXT = "layer-output squared error on Reference inputs"


@dataclass(frozen=True)
class LayerProxy:
    """Layer-output error of one Unit on one batch of Reference inputs."""

    squared_error: float
    mse: float
    cosine: float


class _OneUnit:
    """Enough of a spec for `apply_allocation` to quantize a single Unit."""

    def __init__(self, unit: Unit) -> None:
        self._unit = unit

    def units(self) -> tuple[Unit, ...]:
        return (self._unit,)


def inference_dtype(
    device: torch.device,
    capability: tuple[int, int] | None = None,
) -> torch.dtype:
    """Compute dtype for a forward.

    Ampere and newer can use bf16. Turing (T4, 7.5) and Pascal (P100, 6.0)
    cannot, so they use fp16. CPU stays fp32. KL is always reduced in fp32
    after the forward.
    """

    if device.type != "cuda":
        return torch.float32
    if capability is None:
        if not torch.cuda.is_available():
            raise RuntimeError("cuda was requested but no GPU is visible")
        capability = torch.cuda.get_device_capability(device)
    major = capability[0]
    if major >= 8:
        return torch.bfloat16
    if major >= 6:
        return torch.float16
    return torch.float32


def round_to_nearest_weight(unit: Unit, weight: np.ndarray, bits: int) -> np.ndarray:
    """Fp32 matrix `apply_allocation` would store for this one Unit."""

    matrix = np.asarray(weight, dtype=np.float32)
    applied = apply_allocation(_OneUnit(unit), Allocation({unit.name: bits}), {unit.name: matrix})
    restored = dequantize_weight((unit.out_features, unit.in_features), applied[0].quantized)
    return np.array(restored, dtype=np.float32, copy=True)


def layer_output_proxy(reference: torch.Tensor, quantized: torch.Tensor) -> LayerProxy:
    """Squared error, mean squared error, and cosine of two Unit outputs."""

    gap = reference.detach().float() - quantized.detach().float()
    squared = gap * gap
    ref = reference.detach().float().reshape(1, -1)
    other = quantized.detach().float().reshape(1, -1)
    cosine = float(nn.functional.cosine_similarity(ref, other))
    return LayerProxy(
        squared_error=float(squared.sum()),
        mse=float(squared.mean()),
        cosine=cosine,
    )


def mean_token_kl(reference: torch.Tensor, quantized: torch.Tensor) -> float:
    """Mean over tokens of D_KL(softmax(reference) || softmax(quantized)), in fp32."""

    total, count = _kl_parts(reference, quantized)
    return _mean_kl(total, count)


def correlation_summary(
    predicted: Sequence[float],
    measured: Sequence[float],
) -> dict[str, float | int]:
    """Pearson r, Spearman rho, MAE, and R² of an additive prediction.

    R² is 1 minus the residual sum of squares of `measured - predicted`,
    divided by the variance of `measured`. It is not a refit line.
    """

    if len(predicted) != len(measured):
        raise ValueError("predicted and measured lengths differ")
    if len(predicted) < 2:
        raise ValueError("correlation needs at least two Allocations")
    left = [float(value) for value in predicted]
    right = [float(value) for value in measured]
    count = len(left)
    mean_right = sum(right) / count
    residual = sum((actual - guess) ** 2 for actual, guess in zip(right, left, strict=True))
    total = sum((value - mean_right) ** 2 for value in right)
    if total == 0.0:
        r2 = 1.0 if residual == 0.0 else 0.0
    else:
        r2 = 1.0 - residual / total
    return {
        "n": count,
        "pearson_r": _pearson(left, right),
        "spearman_rho": _pearson(_ranks(left), _ranks(right)),
        "mae": sum(abs(actual - guess) for actual, guess in zip(right, left, strict=True)) / count,
        "r2": r2,
    }


def damage_map(tables: Mapping[str, Any]) -> dict[str, dict[int, float]]:
    """Unit name to bit-width to KL, the table the search consumes."""

    if not tables.get("complete"):
        raise ValueError("damage tables are incomplete")
    mapping: dict[str, dict[int, float]] = {}
    for row in tables["units"]:
        mapping[str(row["name"])] = {int(entry["bits"]): float(entry["kl"]) for entry in row["widths"]}
    return mapping


def predicted_kl(
    spec: ModelSpec,
    damage: Mapping[str, Mapping[int, float]],
    allocation: Allocation,
) -> float:
    """Sum of Unit damages for `allocation`, in `spec.units()` order."""

    total = 0.0
    for unit in spec.units():
        try:
            row = damage[unit.name]
        except KeyError as exc:
            raise ValueError(f"damage is missing {unit.name}") from exc
        bits = allocation.bit_width(unit)
        try:
            total += float(row[bits])
        except KeyError as exc:
            raise ValueError(f"damage is missing {unit.name} at {bits} bits") from exc
    return total


def measure_damage_tables(
    model: nn.Module,
    spec: ModelSpec,
    input_ids: torch.Tensor,
    *,
    batch_size: int = 4,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
    checkpoint_every: int = 7,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """KL and layer-output proxy for every legal `(unit, bit_width)`.

    One parameter is swapped at a time and then restored, so the Reference
    weights are not copied with the whole model. A checkpoint is written
    after every layer and after every `checkpoint_every` Units. A later call
    with the same path skips Units already in the file.
    """

    if input_ids.ndim != 2:
        raise ValueError("calibration ids are a matrix of sequences")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if checkpoint_every < 1:
        raise ValueError("checkpoint interval must be positive")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    resolved = _resolve_device(device)
    _move_model(model, resolved)
    compute_dtype = inference_dtype(resolved)
    done = _load_checkpoint(checkpoint_path, spec, input_ids)
    if done is not None and done.get("complete") and stop_after is None:
        return done

    finished = {str(row["name"]): row for row in (done or {}).get("units", [])}
    parameters = _unit_parameters(model, spec)
    masters = _masters(parameters)
    rows: list[dict[str, Any]] = []
    units = spec.units()
    model.eval()
    try:
        for index, unit in enumerate(units):
            if unit.name in finished:
                rows.append(finished[unit.name])
                continue
            if stop_after is not None and len(rows) >= stop_after:
                return _store_tables(checkpoint_path, spec, input_ids, rows, complete=False)
            rows.append(
                _measure_unit(
                    model,
                    unit,
                    parameters[unit.name],
                    masters[unit.name],
                    input_ids,
                    batch_size=batch_size,
                    device=resolved,
                    compute_dtype=compute_dtype,
                )
            )
            release_memory(resolved)
            next_group = _group(units[index + 1].name) if index + 1 < len(units) else None
            boundary = _group(unit.name) != next_group or len(rows) % checkpoint_every == 0
            if checkpoint_path is not None and boundary and len(rows) < len(units):
                _store_tables(checkpoint_path, spec, input_ids, rows, complete=False)
    finally:
        _restore_all(parameters, masters)
    complete = len(rows) == len(units)
    return _store_tables(checkpoint_path, spec, input_ids, rows, complete=complete)


def sample_allocations(
    spec: ModelSpec,
    budgets: Sequence[int],
    *,
    n: int = 50,
    seed: int = 0,
) -> list[tuple[int, Allocation]]:
    """`n` legal Allocations spread across `budgets`.

    Each draw picks a decoder width from {1, 2, 4, 8, 16} and an Embedding
    width from {4, 8, 16}. While the file is over the Budget, a random Unit
    is lowered one step. A draw that cannot fit is discarded. The repair
    ignores Unit damage. `numpy` Generator `seed` makes the draws repeat.
    """

    if n < 2:
        raise ValueError("additivity needs at least two Allocations")
    if not budgets:
        raise ValueError("additivity needs a Budget range")
    counts = _split_count(n, len(budgets))
    rng = np.random.default_rng(seed)
    drawn: list[tuple[int, Allocation]] = []
    for budget, count in zip(budgets, counts, strict=True):
        if count and budget < file_nbytes(spec, Allocation({u.name: u.allowed_bits()[0] for u in spec.units()})):
            raise ValueError(f"no Allocation fits a Budget of {budget} bytes")
        got = 0
        attempts = 0
        while got < count:
            attempts += 1
            if attempts > 10_000:
                raise RuntimeError(f"no Allocation fits a Budget of {budget} bytes")
            allocation = _draw_allocation(spec, int(budget), rng)
            if allocation is None:
                continue
            drawn.append((int(budget), allocation))
            got += 1
    return drawn


def run_additivity(
    model: nn.Module,
    spec: ModelSpec,
    tables: Mapping[str, Any],
    input_ids: torch.Tensor,
    *,
    budgets: Sequence[int],
    n: int = 50,
    seed: int = 0,
    batch_size: int = 4,
    device: torch.device | None = None,
    output_path: Path | None = None,
    perplexity_ids: torch.Tensor | None = None,
    held_out_ids: torch.Tensor | None = None,
    context_length: int = 512,
) -> dict[str, Any]:
    """Predicted sum of Unit damages against the joint KL of each draw.

    Perplexity is measured only when `perplexity_ids` is given. Held-out KL
    is measured when `held_out_ids` is given, and its correlation is stored
    beside the calibration one.
    """

    damage = damage_map(tables)
    samples = sample_allocations(spec, budgets, n=n, seed=seed)
    resolved = _resolve_device(device)
    _move_model(model, resolved)
    compute_dtype = inference_dtype(resolved)
    parameters = _unit_parameters(model, spec)
    masters = _masters(parameters)
    measured, held_out = _joint_kls(
        model,
        spec,
        samples,
        parameters,
        masters,
        input_ids,
        held_out_ids,
        batch_size=batch_size,
        context_length=context_length,
        device=resolved,
        compute_dtype=compute_dtype,
    )
    rows: list[dict[str, Any]] = []
    for index, ((budget, allocation), joint) in enumerate(zip(samples, measured, strict=True)):
        row: dict[str, Any] = {
            "index": index,
            "budget": budget,
            "file_bytes": file_nbytes(spec, allocation),
            "predicted_kl": predicted_kl(spec, damage, allocation),
            "measured_kl": joint,
            "perplexity": None,
            "bits": _bit_list(spec, allocation),
        }
        if held_out is not None:
            row["held_out_kl"] = held_out[index]
        rows.append(row)
    if perplexity_ids is not None:
        _fill_perplexity(
            model,
            spec,
            samples,
            parameters,
            masters,
            rows,
            perplexity_ids,
            batch_size=batch_size,
            context_length=context_length,
            device=resolved,
            compute_dtype=compute_dtype,
        )
    stable_rows = _stabilize({"rows": rows})["rows"]
    summary = correlation_summary(
        [float(row["predicted_kl"]) for row in stable_rows],
        [float(row["measured_kl"]) for row in stable_rows],
    )
    document: dict[str, Any] = {
        "format": 1,
        "kind": "additivity",
        "model": spec.name,
        "seed": seed,
        "n": n,
        "budgets": [int(budget) for budget in budgets],
        "rows": stable_rows,
        "summary": summary,
    }
    if held_out is not None:
        document["held_out_summary"] = correlation_summary(
            [float(row["predicted_kl"]) for row in stable_rows],
            [float(row["held_out_kl"]) for row in stable_rows],
        )
    if output_path is None:
        return _stabilize(document)
    return write_json(output_path, document)


def score_allocation(
    model: nn.Module,
    spec: ModelSpec,
    allocation: Allocation,
    calibration_ids: torch.Tensor,
    held_out_ids: torch.Tensor | None,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> tuple[float, float | None, float | None]:
    """Calibration KL, WikiText-2 perplexity, and held-out KL.

    Held-out KL is Damage: mean per-token ``D_KL(p_ref || p_q)`` in fp32 on
    the text the search never sees. Perplexity is reported beside it.
    """

    parameters = _unit_parameters(model, spec)
    masters = _masters(parameters)
    with applied_allocation(spec, allocation, parameters, masters):
        calibration = _stream_kl(
            model,
            calibration_ids,
            batch_size=batch_size,
            device=device,
            compute_dtype=compute_dtype,
            reference=masters,
            parameters=parameters,
        )
        perplexity_value = None
        held_out_kl = None
        if held_out_ids is not None:
            held_rows = _token_rows(held_out_ids.reshape(-1), context_length)
            held_out_kl = _stream_kl(
                model,
                held_rows,
                batch_size=batch_size,
                device=device,
                compute_dtype=compute_dtype,
                reference=masters,
                parameters=parameters,
                held_out=True,
            )
            perplexity_value = token_perplexity(
                model,
                held_out_ids.reshape(-1),
                context_length=context_length,
                batch_size=batch_size,
                device=device,
                compute_dtype=compute_dtype,
            )
    return calibration, perplexity_value, held_out_kl


def token_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor,
    *,
    context_length: int,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> float:
    """WikiText-2 perplexity on the same second-half predictions as the baselines."""

    if token_ids.ndim != 1:
        raise ValueError("perplexity reads one token stream")
    first = prediction_start(context_length)
    usable = (int(token_ids.numel()) // context_length) * context_length
    if usable < context_length:
        raise ValueError("held-out text is shorter than the context")
    windows = token_ids[:usable].view(-1, context_length)
    total = 0.0
    count = 0
    for batch in _batches(windows, batch_size):
        logits = _forward_logits(model, batch, device, compute_dtype)
        shift_logits = logits[:, first:-1, :].float()
        shift_labels = batch[:, first + 1:].to(shift_logits.device)
        vocab = shift_logits.shape[-1]
        loss = nn.functional.cross_entropy(
            shift_logits.reshape(-1, vocab),
            shift_labels.reshape(-1),
            reduction="sum",
        )
        total += float(loss.detach().double())
        count += int(shift_labels.numel())
    if count == 0:
        raise ValueError("perplexity has no tokens")
    return math.exp(total / count)


def prediction_start(context_length: int) -> int:
    """First scored logit in a non-overlapping WikiText-2 chunk."""
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        raise TypeError("context length must be an integer")
    if context_length < 3:
        raise ValueError("the second half of the context must cover a prediction")
    return context_length // 2


def reference_arrays(model: nn.Module, spec: ModelSpec) -> dict[str, np.ndarray]:
    """Fp32 copies of every Unit and fixed tensor, for the file writer."""

    named = dict(model.named_parameters())
    arrays: dict[str, np.ndarray] = {}
    for unit in spec.units():
        arrays[unit.name] = _numpy_weight(named[unit.name])
    for fixed in spec.fixed_tensors():
        if fixed.name in named:
            arrays[fixed.name] = _numpy_weight(named[fixed.name])
    return arrays


@contextmanager
def applied_allocation(
    spec: ModelSpec,
    allocation: Allocation,
    parameters: Mapping[str, nn.Parameter],
    masters: Mapping[str, torch.Tensor],
) -> Iterator[None]:
    """Swap every Unit to its round-to-nearest weight, then put the masters back."""

    arrays = {name: _numpy_weight(master) for name, master in masters.items()}
    applied = {item.name: item for item in apply_allocation(spec, allocation, arrays)}
    try:
        for unit in spec.units():
            matrix = dequantize_weight(
                (unit.out_features, unit.in_features),
                applied[unit.name].quantized,
            )
            _copy_matrix(parameters[unit.name], matrix)
        yield
    finally:
        _restore_all(parameters, masters)


def release_memory(device: torch.device) -> None:
    """Drop cached GPU blocks between Units. CPU collection is a no-op for CUDA."""

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_json(path: Path, document: dict[str, Any]) -> dict[str, Any]:
    """Atomically write deterministic JSON and return the values that were written."""

    stable, text = _encoded(document)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return stable


def _measure_unit(
    model: nn.Module,
    unit: Unit,
    parameter: nn.Parameter,
    master: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    module = _module_for(model, unit)
    matrices = {
        bits: round_to_nearest_weight(unit, _numpy_weight(master), bits) for bits in unit.allowed_bits()
    }
    proxy = {bits: _ProxyTotal() for bits in unit.allowed_bits()}
    kl_total = {bits: 0.0 for bits in unit.allowed_bits()}
    unchanged_fp16 = np.array_equal(matrices[16], _numpy_weight(master))
    tokens = 0
    for batch in _batches(input_ids, batch_size):
        captured: dict[str, torch.Tensor] = {}

        def _hook(
            _module: nn.Module,
            args: tuple[torch.Tensor, ...],
            _output: torch.Tensor | tuple[torch.Tensor, ...],
            captured: dict[str, torch.Tensor] = captured,
        ) -> None:
            captured["input"] = args[0].detach()

        handle = module.register_forward_hook(_hook)
        try:
            reference_logits = _forward_logits(model, batch, device, compute_dtype)
        finally:
            handle.remove()
        if "input" not in captured:
            raise RuntimeError(f"{unit.name} did not run on the calibration batch")
        # Both sides are fp32 projections of the Reference inputs. The hook
        # output is not used: under CUDA autocast it would mix the matmul
        # dtype into the proxy.
        reference_out = _projected(module, captured["input"], _numpy_weight(master))
        for bits in unit.allowed_bits():
            quantized = _projected(module, captured["input"], matrices[bits])
            proxy[bits].add(reference_out, quantized)
            del quantized
        tokens += int(reference_logits.shape[0] * reference_logits.shape[1])
        for bits in unit.allowed_bits():
            if bits == 16 and unchanged_fp16:
                continue
            _copy_matrix(parameter, matrices[bits])
            try:
                quantized_logits = _forward_logits(model, batch, device, compute_dtype)
            finally:
                _copy_master(parameter, master)
            part, _count = _kl_parts(reference_logits, quantized_logits)
            kl_total[bits] += part
            del quantized_logits
        del reference_logits
    widths: list[dict[str, float | int]] = []
    for bits in unit.allowed_bits():
        score = proxy[bits].result()
        kl = _mean_kl(kl_total[bits], tokens)
        widths.append(
            {
                "bits": bits,
                "kl": kl,
                "mse": score.mse,
                "cosine": score.cosine,
                "squared_error": score.squared_error,
            }
        )
    return {"name": unit.name, "kind": unit.kind, "widths": widths}


def _projected(module: nn.Module, inputs: torch.Tensor, weight: np.ndarray) -> torch.Tensor:
    values = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32))
    values = values.to(device=inputs.device, dtype=torch.float32)
    if isinstance(module, nn.Embedding):
        return nn.functional.embedding(inputs, values)
    if isinstance(module, nn.Linear):
        bias = None if module.bias is None else module.bias.detach().float()
        return nn.functional.linear(inputs.float(), values, bias)
    raise TypeError(f"{type(module).__name__} is not a Linear or an Embedding")


class _ProxyTotal:
    """Sum of squared errors, and the pieces of a concatenated cosine."""

    def __init__(self) -> None:
        self.squared_error = 0.0
        self.count = 0
        self.dot = 0.0
        self.ref_sq = 0.0
        self.quant_sq = 0.0

    def add(self, reference: torch.Tensor, quantized: torch.Tensor) -> None:
        ref = reference.detach().float().reshape(-1)
        other = quantized.detach().float().reshape(-1)
        gap = ref - other
        self.squared_error += float((gap * gap).sum())
        self.count += int(gap.numel())
        self.dot += float(torch.dot(ref, other))
        self.ref_sq += float(torch.dot(ref, ref))
        self.quant_sq += float(torch.dot(other, other))

    def result(self) -> LayerProxy:
        if self.count == 0:
            raise RuntimeError("layer-output proxy saw no tokens")
        denominator = math.sqrt(self.ref_sq) * math.sqrt(self.quant_sq)
        if denominator == 0.0:
            cosine = 1.0 if self.ref_sq == 0.0 and self.quant_sq == 0.0 else 0.0
        else:
            cosine = self.dot / denominator
        return LayerProxy(
            squared_error=self.squared_error,
            mse=self.squared_error / self.count,
            cosine=cosine,
        )


def _joint_kls(
    model: nn.Module,
    spec: ModelSpec,
    samples: Sequence[tuple[int, Allocation]],
    parameters: Mapping[str, nn.Parameter],
    masters: Mapping[str, torch.Tensor],
    calibration_ids: torch.Tensor,
    held_out_ids: torch.Tensor | None,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> tuple[list[float], list[float] | None]:
    measured: list[float] = []
    held_rows = None if held_out_ids is None else _token_rows(held_out_ids, context_length)
    held: list[float] | None = [] if held_rows is not None else None
    for _budget, allocation in samples:
        with applied_allocation(spec, allocation, parameters, masters):
            measured.append(
                _stream_kl(
                    model,
                    calibration_ids,
                    batch_size=batch_size,
                    device=device,
                    compute_dtype=compute_dtype,
                    reference=masters,
                    parameters=parameters,
                )
            )
            if held_rows is not None and held is not None:
                held.append(
                    _stream_kl(
                        model,
                        held_rows,
                        batch_size=batch_size,
                        device=device,
                        compute_dtype=compute_dtype,
                        reference=masters,
                        parameters=parameters,
                        held_out=True,
                    )
                )
        release_memory(device)
    return measured, held


def _stream_kl(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    reference: Mapping[str, torch.Tensor],
    parameters: Mapping[str, nn.Parameter],
    held_out: bool = False,
) -> float:
    """KL of the current weights against `reference` masters.

    The current weights stay installed. Reference logits are computed by
    putting the masters back for one forward, then restoring the current
    weights. Callers that need the Allocation in place wrap this in
    `applied_allocation`, which restores the masters when the block exits.
    """

    current = {name: parameter.detach().clone() for name, parameter in parameters.items()}
    total = 0.0
    count = 0
    try:
        for batch in _batches(input_ids, batch_size):
            _restore_all(parameters, reference)
            reference_logits = _forward_logits(model, batch, device, compute_dtype)
            _restore_all(parameters, current)
            quantized_logits = _forward_logits(model, batch, device, compute_dtype)
            if held_out:
                first = prediction_start(batch.shape[1])
                reference_logits = reference_logits[:, first:-1]
                quantized_logits = quantized_logits[:, first:-1]
            part, tokens = _kl_parts(reference_logits, quantized_logits)
            total += part
            count += tokens
            del reference_logits, quantized_logits
    finally:
        _restore_all(parameters, current)
    return _mean_kl(total, count)


def _fill_perplexity(
    model: nn.Module,
    spec: ModelSpec,
    samples: Sequence[tuple[int, Allocation]],
    parameters: Mapping[str, nn.Parameter],
    masters: Mapping[str, torch.Tensor],
    rows: list[dict[str, Any]],
    token_ids: torch.Tensor,
    *,
    batch_size: int,
    context_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> None:
    flat = token_ids.reshape(-1)
    for row, (_budget, allocation) in zip(rows, samples, strict=True):
        with applied_allocation(spec, allocation, parameters, masters):
            row["perplexity"] = token_perplexity(
                model,
                flat,
                context_length=context_length,
                batch_size=batch_size,
                device=device,
                compute_dtype=compute_dtype,
            )


def _token_rows(token_ids: torch.Tensor, context_length: int) -> torch.Tensor:
    """Matrix of sequences. A stream is cut into non-overlapping windows."""

    if token_ids.ndim == 2:
        return token_ids
    if token_ids.ndim != 1:
        raise ValueError("token ids are a stream or a matrix of sequences")
    prediction_start(context_length)
    usable = (int(token_ids.numel()) // context_length) * context_length
    if usable < context_length:
        raise ValueError("held-out text is shorter than the context")
    return token_ids[:usable].view(-1, context_length)


def _forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    batch = input_ids.to(device)
    use_autocast = device.type == "cuda" and compute_dtype != torch.float32
    with torch.inference_mode():
        if use_autocast:
            with torch.autocast(device_type=device.type, dtype=compute_dtype):
                output = model(input_ids=batch)
        else:
            output = model(input_ids=batch)
    if isinstance(output, torch.Tensor):
        return output
    logits = getattr(output, "logits", None)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("model forward must return logits")
    return logits


def _kl_parts(reference: torch.Tensor, quantized: torch.Tensor) -> tuple[float, int]:
    if reference.shape != quantized.shape:
        raise ValueError("logit tensors have different shapes")
    # Qwen has 151,936 logits per token. Bound fp32 temporaries independently
    # of the number of sequences in the batch.
    total = reference.new_zeros((), dtype=torch.float64)
    step = max(1, (8 << 20) // reference.shape[-1])
    refs = reference.detach().reshape(-1, reference.shape[-1])
    others = quantized.detach().reshape_as(refs)
    for start in range(0, len(refs), step):
        log_p = torch.log_softmax(refs[start:start + step].float(), dim=-1)
        log_q = torch.log_softmax(others[start:start + step].float(), dim=-1)
        total += (log_p.exp() * (log_p - log_q)).sum(dim=-1).double().sum()
    return float(total), len(refs)


def _mean_kl(total: float, count: int) -> float:
    if count <= 0:
        raise ValueError("KL needs at least one token")
    value = total / count
    if value < 0.0:
        if value < -1e-4:
            raise ValueError(f"KL is negative ({value})")
        return 0.0
    if value == 0.0:
        return 0.0
    return value


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    count = len(left)
    mean_left = sum(left) / count
    mean_right = sum(right) / count
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=True))
    left_sq = sum((a - mean_left) ** 2 for a in left)
    right_sq = sum((b - mean_right) ** 2 for b in right)
    if left_sq == 0.0 and right_sq == 0.0:
        return 1.0
    if left_sq == 0.0 or right_sq == 0.0:
        return 0.0
    return numerator / math.sqrt(left_sq * right_sq)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + 1 + end + 1) / 2.0
        for position in range(start, end + 1):
            ranks[order[position]] = average
        start = end + 1
    return ranks


def _draw_allocation(spec: ModelSpec, budget: int, rng: np.random.Generator) -> Allocation | None:
    units = spec.units()
    bits: dict[str, int] = {}
    for unit in units:
        allowed = unit.allowed_bits()
        bits[unit.name] = int(allowed[int(rng.integers(0, len(allowed)))])
    limit = sum(len(unit.allowed_bits()) for unit in units)
    for _step in range(limit + 1):
        allocation = Allocation(dict(bits))
        if file_nbytes(spec, allocation) <= budget:
            return allocation
        movable = [unit for unit in units if unit.allowed_bits().index(bits[unit.name]) > 0]
        if not movable:
            return None
        chosen = movable[int(rng.integers(0, len(movable)))]
        allowed = chosen.allowed_bits()
        bits[chosen.name] = allowed[allowed.index(bits[chosen.name]) - 1]
    return None


def _split_count(n: int, slots: int) -> list[int]:
    base, extra = divmod(n, slots)
    return [base + (1 if index < extra else 0) for index in range(slots)]


def _bit_list(spec: ModelSpec, allocation: Allocation) -> list[dict[str, int | str]]:
    return [{"name": unit.name, "bits": allocation.bit_width(unit)} for unit in spec.units()]


def _batches(input_ids: torch.Tensor, batch_size: int) -> Iterator[torch.Tensor]:
    for start in range(0, int(input_ids.shape[0]), batch_size):
        yield input_ids[start : start + batch_size]


def _resolve_device(device: torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _move_model(model: nn.Module, device: torch.device) -> None:
    if next(model.parameters()).device != device:
        model.to(device)
    model.eval()
    model.requires_grad_(False)


def _unit_parameters(model: nn.Module, spec: ModelSpec) -> dict[str, nn.Parameter]:
    named = dict(model.named_parameters())
    missing = [unit.name for unit in spec.units() if unit.name not in named]
    if missing:
        raise KeyError(f"model is missing {missing[0]}")
    return {unit.name: named[unit.name] for unit in spec.units()}


def _masters(parameters: Mapping[str, nn.Parameter]) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().float().cpu().contiguous().clone() for name, parameter in parameters.items()}


def _numpy_weight(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().contiguous().numpy()


def _copy_matrix(parameter: nn.Parameter, matrix: np.ndarray) -> None:
    values = torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32))
    parameter.data.copy_(values.to(dtype=parameter.dtype, device=parameter.device))


def _copy_master(parameter: nn.Parameter, master: torch.Tensor) -> None:
    parameter.data.copy_(master.to(dtype=parameter.dtype, device=parameter.device))


def _restore_all(parameters: Mapping[str, nn.Parameter], masters: Mapping[str, torch.Tensor]) -> None:
    for name, parameter in parameters.items():
        _copy_master(parameter, masters[name])


def _module_for(model: nn.Module, unit: Unit) -> nn.Module:
    name = unit.name.removesuffix(".weight")
    try:
        return model.get_submodule(name)
    except AttributeError as exc:
        raise KeyError(f"model is missing {name}") from exc


def _group(name: str) -> str:
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
        return parts[2]
    return "embedding"


def _tables_document(
    spec: ModelSpec,
    input_ids: torch.Tensor,
    rows: list[dict[str, Any]],
    *,
    complete: bool,
) -> dict[str, Any]:
    return {
        "format": 1,
        "kind": "unit-damage",
        "complete": complete,
        "model": spec.name,
        "calibration": calibration_identity(input_ids),
        "kl": _KL_TEXT,
        "proxy": _PROXY_TEXT,
        "units": rows,
    }


def _store_tables(
    path: Path | None,
    spec: ModelSpec,
    input_ids: torch.Tensor,
    rows: list[dict[str, Any]],
    *,
    complete: bool,
) -> dict[str, Any]:
    document = _tables_document(spec, input_ids, rows, complete=complete)
    if path is None:
        return _stabilize(document)
    return write_json(path, document)


def calibration_identity(input_ids: torch.Tensor) -> dict[str, Any]:
    return {
        "sequences": int(input_ids.shape[0]),
        "sequence_length": int(input_ids.shape[1]),
        "sha256": sha256_tokens(input_ids.detach().cpu().numpy()),
    }


def _load_checkpoint(
    path: Path | None,
    spec: ModelSpec,
    input_ids: torch.Tensor,
) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") != 1 or document.get("kind") != "unit-damage":
        raise ValueError(f"{path} is not a Unit damage checkpoint")
    if document.get("model") != spec.name:
        raise ValueError(f"checkpoint model is {document.get('model')}, expected {spec.name}")
    if document.get("calibration") != calibration_identity(input_ids):
        raise ValueError("checkpoint calibration does not match this run")
    return document


def _dumps(document: object) -> str:
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _encoded(document: dict[str, Any]) -> tuple[dict[str, Any], str]:
    text = _dumps(document)
    stable = json.loads(text)
    rewritten = _dumps(stable)
    if rewritten != text:
        stable = json.loads(rewritten)
        rewritten = _dumps(stable)
    return stable, rewritten


def _stabilize(document: dict[str, Any]) -> dict[str, Any]:
    stable, _text = _encoded(document)
    return stable
