"""Ten Budgets from the 2-bit file to the 8-bit file, plus the fp16 floor.

The sweep scores exact, greedy and uniform Allocations at every Budget
and one all-fp16 file outside the sweep. Every Allocation is written as an MPQ1 file
whose `st_size` is `file_nbytes`, then scored with calibration KL, held-out KL
(Damage), and WikiText-2 perplexity.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from bitbudget.damage import (
    calibration_identity,
    damage_map,
    inference_dtype,
    predicted_kl,
    reference_arrays,
    release_memory,
    score_allocation,
    write_json,
)
from bitbudget.load import sha256_tokens
from bitbudget.search import exact_allocation, greedy_allocation, uniform_baseline
from bitbudget.serialize import file_nbytes, write_file
from bitbudget.spec import Allocation, ModelSpec, uniform_allocation

SWEEP_POINTS = 10


def evenly_spaced_budgets(low: int, high: int, count: int = SWEEP_POINTS) -> list[int]:
    """`count` whole-file Budgets from `low` through `high`, endpoints included."""

    if count < 2:
        raise ValueError("the sweep needs at least two Budgets")
    if high < low:
        raise ValueError("the high Budget is below the low Budget")
    span = high - low
    denominator = count - 1
    return [low + (span * index + denominator // 2) // denominator for index in range(count)]


def spec_budgets(spec: ModelSpec) -> tuple[list[int], int]:
    """The 10-point band from the 2-bit file to the 8-bit file, and the fp16 floor.

    On Qwen2.5-0.5B those files are 173,179,536 bytes, 509,616,833 bytes, and
    988,099,859 bytes.
    """

    low = file_nbytes(spec, uniform_allocation(spec, 2, 4))
    high = file_nbytes(spec, uniform_allocation(spec, 8, 8))
    floor = file_nbytes(spec, uniform_allocation(spec, 16, 16))
    return evenly_spaced_budgets(low, high, SWEEP_POINTS), floor


def run_sweep(
    model: nn.Module,
    spec: ModelSpec,
    tables: dict[str, Any],
    calibration_ids: torch.Tensor,
    held_out_ids: torch.Tensor,
    *,
    output_path: Path,
    file_dir: Path,
    batch_size: int = 4,
    context_length: int = 512,
    device: torch.device | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Score one Allocation per method at each Budget, checkpointing every point."""

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    budgets, floor = spec_budgets(spec)
    plan = [(int(budget), "sweep", index) for index, budget in enumerate(budgets)]
    plan.append((floor, "fp16_floor", len(budgets)))
    damage = damage_map(tables)
    resolved = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device != resolved:
        model.to(resolved)
    model.eval()
    compute_dtype = inference_dtype(resolved)
    inputs = {
        "calibration": calibration_identity(calibration_ids),
        "held_out_sha256": sha256_tokens(held_out_ids.detach().cpu().numpy()),
        "context_length": context_length,
        "compute_dtype": str(compute_dtype),
        "damage_sha256": hashlib.sha256(json.dumps(damage, sort_keys=True).encode()).hexdigest(),
    }
    done = _load_points(output_path, spec, budgets, floor, inputs)
    arrays = None
    points: list[dict[str, Any]] = []
    for budget, kind, index in plan:
        previous = done.get(index)
        if previous is not None and _point_ready(previous, spec, file_dir, index, kind, budget):
            points.append(previous)
            continue
        if stop_after is not None and len(points) >= stop_after:
            return _store(output_path, spec, budgets, floor, points, inputs, complete=False)
        if arrays is None:
            arrays = reference_arrays(model, spec)
        point = _score_point(
            model,
            spec,
            damage,
            arrays,
            calibration_ids,
            held_out_ids,
            budget=budget,
            kind=kind,
            index=index,
            file_dir=file_dir,
            batch_size=batch_size,
            context_length=context_length,
            device=resolved,
            compute_dtype=compute_dtype,
        )
        points.append(point)
        release_memory(resolved)
        if len(points) < len(plan):
            _store(output_path, spec, budgets, floor, points, inputs, complete=False)
    return _store(output_path, spec, budgets, floor, points, inputs, complete=True)


def _score_point(
    model: nn.Module,
    spec: ModelSpec,
    damage: dict[str, dict[int, float]],
    arrays: dict[str, Any],
    calibration_ids: torch.Tensor,
    held_out_ids: torch.Tensor,
    *,
    budget: int,
    kind: str,
    index: int,
    file_dir: Path,
    batch_size: int,
    context_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
) -> dict[str, Any]:
    methods = _methods(spec, budget, damage, kind)
    point: dict[str, Any] = {
        "budget": budget,
        "kind": kind,
        "index": index,
        "exact": None,
        "greedy": None,
        "uniform": None,
    }
    for name, allocation, decoder_bits, embedding_bits in methods:
        point[name] = _write_and_score(
            model,
            spec,
            allocation,
            arrays,
            damage,
            calibration_ids,
            held_out_ids,
            budget=budget,
            path=file_dir / f"{kind}-{index:02d}-{name}.mpq",
            batch_size=batch_size,
            context_length=context_length,
            device=device,
            compute_dtype=compute_dtype,
            decoder_bits=decoder_bits,
            embedding_bits=embedding_bits,
        )
    return point


def _methods(
    spec: ModelSpec,
    budget: int,
    damage: dict[str, dict[int, float]],
    kind: str,
) -> list[tuple[str, Allocation, int | None, int | None]]:
    if kind == "fp16_floor":
        return [("uniform", uniform_allocation(spec, 16, 16), 16, 16)]
    baseline = uniform_baseline(spec, budget)
    return [
        ("exact", exact_allocation(spec, budget, damage).allocation, None, None),
        ("greedy", greedy_allocation(spec, budget, damage).allocation, None, None),
        ("uniform", baseline.allocation, baseline.decoder_bits, baseline.embedding_bits),
    ]


def _write_and_score(
    model: nn.Module,
    spec: ModelSpec,
    allocation: Allocation,
    arrays: dict[str, Any],
    damage: dict[str, dict[int, float]],
    calibration_ids: torch.Tensor,
    held_out_ids: torch.Tensor,
    *,
    budget: int,
    path: Path,
    batch_size: int,
    context_length: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    decoder_bits: int | None,
    embedding_bits: int | None,
) -> dict[str, Any]:
    written = write_file(path, spec, allocation, arrays)
    size = path.stat().st_size
    expected = file_nbytes(spec, allocation)
    if written != expected or size != expected:
        raise RuntimeError(f"wrote {written} bytes and stat reports {size}, file_nbytes is {expected}")
    calibration_kl, perplexity, held_out_kl = score_allocation(
        model,
        spec,
        allocation,
        calibration_ids,
        held_out_ids,
        batch_size=batch_size,
        context_length=context_length,
        device=device,
        compute_dtype=compute_dtype,
    )
    if perplexity is None or held_out_kl is None:
        raise RuntimeError("the sweep measures perplexity and held-out KL")
    return {
        "file_bytes": expected,
        "st_size": size,
        "path": str(path),
        "predicted_kl": predicted_kl(spec, damage, allocation),
        "calibration_kl": calibration_kl,
        "held_out_kl": held_out_kl,
        "damage": held_out_kl,
        "perplexity": perplexity,
        "unspent_bytes": budget - expected,
        "decoder_bits": decoder_bits,
        "embedding_bits": embedding_bits,
        "bits": [{"name": unit.name, "bits": allocation.bit_width(unit)} for unit in spec.units()],
    }


def _point_ready(
    point: dict[str, Any], spec: ModelSpec, file_dir: Path, index: int, kind: str, budget: int,
) -> bool:
    if point.get("budget") != budget or point.get("kind") != kind:
        return False
    methods = ("uniform",) if kind == "fp16_floor" else ("exact", "greedy", "uniform")
    for method in methods:
        row = point.get(method)
        if not isinstance(row, dict):
            return False
        if any(row.get(key) is None for key in ("calibration_kl", "held_out_kl", "damage", "perplexity", "predicted_kl")):
            return False
        path = file_dir / f"{kind}-{index:02d}-{method}.mpq"
        if row.get("path") != str(path) or not path.is_file():
            return False
        try:
            allocation = Allocation({item["name"]: item["bits"] for item in row["bits"]})
            size = file_nbytes(spec, allocation)
        except (KeyError, ValueError, TypeError):
            return False
        if size > budget or not (size == row.get("file_bytes") == row.get("st_size") == path.stat().st_size):
            return False
    return True


def _load_points(
    path: Path,
    spec: ModelSpec,
    budgets: list[int],
    floor: int,
    inputs: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") != 1 or document.get("kind") != "sweep":
        raise ValueError(f"{path} is not a sweep checkpoint")
    if document.get("model") != spec.name:
        raise ValueError(f"checkpoint model is {document.get('model')}, expected {spec.name}")
    if document.get("budgets") != budgets or document.get("fp16_floor_bytes") != floor:
        raise ValueError("checkpoint Budgets do not match this sweep")
    if document.get("inputs") != inputs:
        raise ValueError("checkpoint inputs do not match this sweep. Use --fresh to start over.")
    return {int(point["index"]): point for point in document.get("points", [])}


def _store(
    path: Path,
    spec: ModelSpec,
    budgets: list[int],
    floor: int,
    points: list[dict[str, Any]],
    inputs: dict[str, Any],
    *,
    complete: bool,
) -> dict[str, Any]:
    document = {
        "format": 1,
        "kind": "sweep",
        "complete": complete,
        "model": spec.name,
        "search": "bitbudget.search",
        "inputs": inputs,
        "budgets": budgets,
        "fp16_floor_bytes": floor,
        "points": points,
    }
    return write_json(path, document)
