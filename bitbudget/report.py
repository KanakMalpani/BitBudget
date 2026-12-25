"""Pareto chart, allocation heatmap, and additivity summary.

The x-axis is the Budget: the byte size of the whole serialized file.
WikiText-2 perplexity is the y-axis of that chart. Damage, held-out token
KL from the Reference, is reported beside it. llama.cpp k-quants stay on
the perplexity chart only, because a k-quant file does not give us a
next-token distribution we can treat as ours.
"""

import json
import math
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Never, Sequence

from bitbudget.damage import prediction_start
from bitbudget.serialize import file_nbytes
from bitbudget.spec import PROJECTION_ORDER, QWEN_0_5B, ModelSpec, uniform_allocation
from bitbudget.sweep import spec_budgets

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # matplotlib is not a project dependency
    matplotlib = None
    plt = None

BASELINE_FIELDS = (
    "method",
    "file_nbytes",
    "bits_per_param_effective",
    "wikitext2_ppl",
    "nll",
    "tokens",
    "notes",
)
DOCUMENT_FIELDS = ("context_length", "dry_run", "model", "n_parameters", "records", "schema")
SCHEMA = "bitbudget.baselines.v1"
REPORT_SCHEMA = "bitbudget.report.v1"
CONTEXT_LENGTH = 512
UNIFORM_RUNGS = ((1, 4), (2, 4), (4, 4), (8, 8), (16, 16))
KQUANT_TYPES = ("Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M")
EMBEDDING_NAME = "model.embed_tokens.weight"

SeriesName = Literal["exact", "greedy", "uniform", "kquant", "floor", "other"]
ResultKind = Literal["baselines", "additivity", "damage", "sweep"]

_UNIT_NAME = re.compile(r"^model\.layers\.(\d+)\.(.+)\.weight$")
_FINAL_PPL = re.compile(
    r"Final estimate:\s*PPL\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)
_CHUNKS = re.compile(
    r"calculating perplexity over\s+(\d+)\s+chunks,\s*n_ctx=(\d+)",
    re.IGNORECASE,
)
_IGNORED_NAMES = {"report_summary.json"}
_SERIES_COLOR = {
    "exact": "#1f4e79",
    "greedy": "#b85c38",
    "uniform": "#2e7d4f",
    "kquant": "#6c3483",
    "floor": "#1a1a1a",
    "other": "#5d6d7e",
}
_BIT_COLOR = {1: "#1b4f72", 2: "#1a7a4c", 4: "#c4a000", 8: "#d35400", 16: "#7b241c"}
_PNG_WIDTH = 960
_PNG_HEIGHT = 540


def _unreachable(value: Never) -> Never:
    raise AssertionError(value)


def _bit_key(value: object) -> int | None:
    if isinstance(value, str):
        if not value.isdigit():
            return None
        return int(value)
    return _whole(value)


@dataclass(frozen=True)
class ParetoPoint:
    """One file on the perplexity chart. ``damage`` is held-out token KL when it was measured."""

    method: str
    series: str
    file_nbytes: int
    wikitext2_ppl: float
    damage: float | None = None


@dataclass(frozen=True)
class DamageCurvePoint:
    """One Allocation on the Damage chart. k-quants are never placed here."""

    method: str
    series: str
    file_nbytes: int
    damage: float


@dataclass(frozen=True)
class EvalPoint:
    """One measured Allocation, or one external baseline file."""

    method: str
    series: str
    file_nbytes: int | None
    budget: int | None
    unspent_bytes: int | None
    wikitext2_ppl: float | None
    damage: float | None
    sum_unit_damage: float | None
    allocation: tuple[tuple[str, int], ...] | None
    source: str


@dataclass(frozen=True)
class AdditivityRow:
    """Predicted sum of Unit damages against a joint measurement."""

    split: str
    predicted_sum: float
    measured_kl: float | None
    measured_ppl: float | None


@dataclass(frozen=True)
class DamageRow:
    """Unit damage for one Unit at one bit-width."""

    name: str
    bits: int
    unit_damage: float
    layer_output_error: float | None


@dataclass(frozen=True)
class Study:
    """The result files the report was able to read."""

    points: tuple[EvalPoint, ...]
    additivity: tuple[AdditivityRow, ...]
    damage: tuple[DamageRow, ...]
    inputs: tuple[str, ...]
    ignored: tuple[str, ...]


def parameter_count(spec: ModelSpec) -> int:
    """Unique parameters, with the tied Embedding counted once."""

    weights = sum(unit.n_weights for unit in spec.units())
    fixed = sum(tensor.numel for tensor in spec.fixed_tensors())
    return weights + fixed


def uniform_method(decoder_bits: int, embedding_bits: int) -> str:
    return f"uniform_rtn_{decoder_bits}_{embedding_bits}"


def sweep_budgets(spec: ModelSpec | None = None) -> tuple[int, ...]:
    """Ten whole-file Budgets, evenly spaced from the 2-bit file to the 8-bit file.

    The endpoints are those two files, header included. The all-16-bit file
    stays outside the sweep.
    """

    budgets, _ = spec_budgets(spec or QWEN_0_5B)
    return tuple(budgets)


def kquant_method(name: str) -> str:
    return f"llama_cpp_{name}"


def baseline_methods() -> tuple[str, ...]:
    methods = [uniform_method(decoder, embedding) for decoder, embedding in UNIFORM_RUNGS]
    methods.extend(kquant_method(name) for name in KQUANT_TYPES)
    return tuple(methods)


def bits_per_param_effective(file_nbytes_value: int, n_parameters: int) -> float:
    """Whole-file bits divided by the Reference parameter count. A label, not the Budget."""

    if n_parameters <= 0:
        raise ValueError("parameter count must be positive")
    return (file_nbytes_value * 8) / n_parameters


def scored_tokens_per_chunk(context_length: int) -> int:
    """Predictions in one llama-perplexity window.

    The default tool scores the second half of each context. With a context
    of 512 that is 255 tokens: logits at positions 256..510 predict tokens
    257..511.
    """

    first = prediction_start(context_length)
    return context_length - first - 1


def average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks. Tied values share the average of the ranks they span."""

    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + end) / 2 + 1
        for cursor in range(start, end + 1):
            ranks[order[cursor]] = float(average)
        start = end + 1
    return ranks


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation. ``None`` when either series does not vary."""

    if len(xs) != len(ys):
        raise ValueError("correlation inputs must have the same length")
    count = len(xs)
    if count < 2:
        return None
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    dx = [value - mean_x for value in xs]
    dy = [value - mean_y for value in ys]
    sxx = sum(value * value for value in dx)
    syy = sum(value * value for value in dy)
    if sxx == 0.0 or syy == 0.0:
        return None
    sxy = sum(left * right for left, right in zip(dx, dy, strict=True))
    return sxy / math.sqrt(sxx * syy)


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Spearman rank correlation, with average ranks for ties."""

    if len(xs) != len(ys):
        raise ValueError("correlation inputs must have the same length")
    if len(xs) < 2:
        return None
    return pearson(average_ranks(xs), average_ranks(ys))


def pareto_frontier(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Files no other file weakly beats on both size and perplexity.

    Smaller files and lower perplexity are better. A tie on both stays.
    The result is ordered by file size, then perplexity, then method.
    """

    return _undominated(points, lambda point: point.wikitext2_ppl)


def damage_frontier(points: Sequence[DamageCurvePoint]) -> list[DamageCurvePoint]:
    """Allocations no other Allocation weakly beats on both size and Damage.

    Smaller files and lower held-out KL are better. k-quants are not inputs.
    """

    return _undominated(points, lambda point: point.damage)


def _undominated(points, y_of):
    frontier = []
    for point in points:
        y_point = y_of(point)
        dominated = False
        for other in points:
            if other is point:
                continue
            y_other = y_of(other)
            not_larger = other.file_nbytes <= point.file_nbytes
            not_worse = y_other <= y_point
            strictly = other.file_nbytes < point.file_nbytes or y_other < y_point
            if not_larger and not_worse and strictly:
                dominated = True
                break
        if not dominated:
            frontier.append(point)
    frontier.sort(key=lambda point: (point.file_nbytes, y_of(point), point.method))
    return frontier


def series_for(method: str) -> SeriesName:
    """Chart series for a method name."""

    lowered = method.strip().lower()
    if lowered in {"fp16", "fp16_floor", "floor"} or lowered.endswith("_16_16") or lowered.endswith("16/16"):
        return "floor"
    if lowered in {"exact", "exact_ilp", "ilp", "cbc"}:
        return "exact"
    if lowered == "greedy":
        return "greedy"
    if lowered.startswith("uniform"):
        return "uniform"
    if lowered.startswith("llama_cpp_") or lowered in {name.lower() for name in KQUANT_TYPES}:
        return "kquant"
    return "other"


def dumps(document: object) -> str:
    """Deterministic JSON. ``NaN`` is rejected so a file can be diffed."""

    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def dry_run_document(spec: ModelSpec | None = None) -> dict[str, object]:
    """Schema-valid baselines with sizes from the formula and no perplexity."""

    model = spec or QWEN_0_5B
    count = parameter_count(model)
    records: list[dict[str, object]] = []
    for decoder_bits, embedding_bits in UNIFORM_RUNGS:
        allocation = uniform_allocation(model, decoder_bits, embedding_bits)
        size = file_nbytes(model, allocation)
        records.append(
            baseline_record(
                uniform_method(decoder_bits, embedding_bits),
                size,
                None,
                None,
                None,
                (
                    "dry-run: file_nbytes is the whole-file Budget from the size formula, "
                    "which equals Path.stat().st_size of the serialized Allocation. "
                    "WikiText-2 perplexity was not measured."
                ),
                count,
            )
        )
    for name in KQUANT_TYPES:
        records.append(
            baseline_record(
                kquant_method(name),
                None,
                None,
                None,
                None,
                (
                    "dry-run: llama-quantize and llama-perplexity were not run. "
                    "file_nbytes stays empty until the quantized GGUF is stat'ed."
                ),
                count,
            )
        )
    return {
        "context_length": CONTEXT_LENGTH,
        "dry_run": True,
        "model": model.name,
        "n_parameters": count,
        "records": records,
        "schema": SCHEMA,
    }


def validate_baselines(document: object, spec: ModelSpec | None = None) -> None:
    """Raise ``ValueError`` when ``document`` is not a baselines file."""

    model = spec or QWEN_0_5B
    if not isinstance(document, dict):
        raise ValueError("baselines document must be a JSON object")
    missing = [key for key in DOCUMENT_FIELDS if key not in document]
    if missing:
        raise ValueError("baselines document is missing " + ", ".join(missing))
    extra = [key for key in document if key not in DOCUMENT_FIELDS]
    if extra:
        raise ValueError("baselines document has unexpected fields: " + ", ".join(sorted(extra)))
    if document["schema"] != SCHEMA:
        raise ValueError(f"baselines schema is {document['schema']}, expected {SCHEMA}")
    if document["model"] != model.name:
        raise ValueError(f"baselines model is {document['model']}, expected {model.name}")
    count = parameter_count(model)
    if document["n_parameters"] != count:
        raise ValueError(f"n_parameters is {document['n_parameters']}, expected {count}")
    context = document["context_length"]
    if isinstance(context, bool) or not isinstance(context, int) or context < 2:
        raise ValueError("context_length must be an integer of at least 2")
    if not isinstance(document["dry_run"], bool):
        raise ValueError("dry_run must be a boolean")
    if document["dry_run"] and context != CONTEXT_LENGTH:
        raise ValueError(f"dry-run context_length is {context}, expected {CONTEXT_LENGTH}")
    records = document["records"]
    if not isinstance(records, list):
        raise ValueError("records must be a list")
    expected = baseline_methods()
    if [row.get("method") if isinstance(row, dict) else None for row in records] != list(expected):
        raise ValueError("records must list the uniform rungs and the four k-quants, in that order")
    for record, method in zip(records, expected, strict=True):
        _validate_record(record, method, document["dry_run"], model, count)


def parse_llama_perplexity(log: str) -> dict[str, object]:
    """Read the final perplexity line and the chunk count above it."""

    found = _FINAL_PPL.search(log)
    if found is None:
        raise ValueError("llama-perplexity log has no Final estimate PPL")
    perplexity = float(found.group(1))
    if not math.isfinite(perplexity) or perplexity <= 0.0:
        raise ValueError("llama-perplexity reported a non-positive perplexity")
    chunks = _CHUNKS.search(log)
    if chunks is None:
        raise ValueError("llama-perplexity log does not say how many chunks were scored")
    n_chunks = int(chunks.group(1))
    n_ctx = int(chunks.group(2))
    per_chunk = scored_tokens_per_chunk(n_ctx)
    tokens = n_chunks * per_chunk
    return {
        "nll": math.log(perplexity) * tokens,
        "notes": (
            f"llama-perplexity Final estimate over {n_chunks} chunks at n_ctx={n_ctx}; "
            f"tokens are the {per_chunk} second-half predictions in each chunk; "
            "nll is reconstructed from the printed perplexity"
        ),
        "tokens": tokens,
        "wikitext2_ppl": perplexity,
    }


def load_results(directory: Path) -> Study:
    """Read ``results/*.json`` and skip files that are not measurements."""

    points: list[EvalPoint] = []
    additivity: list[AdditivityRow] = []
    damage: list[DamageRow] = []
    inputs: list[str] = []
    ignored: list[str] = []
    if not directory.is_dir():
        raise FileNotFoundError(f"results directory {directory} does not exist")
    for path in sorted(directory.glob("*.json")):
        if path.name in _IGNORED_NAMES:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            ignored.append(path.name)
            continue
        kind = _classify(path.name, data)
        if kind is None:
            ignored.append(path.name)
            continue
        inputs.append(path.name)
        if kind == "baselines":
            points.extend(_points_from_baselines(data, path.name))
        elif kind == "additivity":
            additivity.extend(_additivity_rows(data))
        elif kind == "damage":
            damage.extend(_damage_rows(data))
        elif kind == "sweep":
            points.extend(_points_from_sweep(data, path.name))
        else:
            _unreachable(kind)
    return Study(
        points=tuple(points),
        additivity=tuple(additivity),
        damage=tuple(damage),
        inputs=tuple(inputs),
        ignored=tuple(ignored),
    )


def generate_report(results_dir: Path, output_dir: Path) -> dict[str, object]:
    """Write the markdown report, summary JSON, and the plots."""

    study = load_results(results_dir)
    summary = build_summary(study)
    output_dir.mkdir(parents=True, exist_ok=True)
    pareto_points = _pareto_points(study)
    frontier = pareto_frontier(pareto_points)
    damage_points = _damage_curve_points(study)
    damage_front = damage_frontier(damage_points)
    (output_dir / "pareto.svg").write_text(_pareto_svg(pareto_points, frontier), encoding="utf-8")
    (output_dir / "damage_pareto.svg").write_text(_damage_svg(damage_points, damage_front), encoding="utf-8")
    (output_dir / "heatmap.svg").write_text(_heatmap_svg(study.points), encoding="utf-8")
    (output_dir / "additivity.svg").write_text(_additivity_svg(study.additivity), encoding="utf-8")
    _write_pareto_png(output_dir / "pareto.png", pareto_points, frontier)
    _write_damage_png(output_dir / "damage_pareto.png", damage_points, damage_front)
    _write_heatmap_png(output_dir / "heatmap.png", study.points)
    _write_additivity_png(output_dir / "additivity.png", study.additivity)
    (output_dir / "REPORT.md").write_text(_markdown(study, summary), encoding="utf-8")
    (output_dir / "report_summary.json").write_text(dumps(summary), encoding="utf-8")
    return summary


def build_summary(study: Study) -> dict[str, object]:
    """Machine-readable twin of ``REPORT.md``."""

    pareto_points = _pareto_points(study)
    frontier = pareto_frontier(pareto_points)
    frontier_keys = {(point.method, point.file_nbytes, point.wikitext2_ppl) for point in frontier}
    listed = []
    for point in sorted(pareto_points, key=lambda item: (item.file_nbytes, item.wikitext2_ppl, item.method)):
        listed.append(
            {
                "damage": point.damage,
                "file_nbytes": point.file_nbytes,
                "method": point.method,
                "on_frontier": (point.method, point.file_nbytes, point.wikitext2_ppl) in frontier_keys,
                "series": point.series,
                "wikitext2_ppl": point.wikitext2_ppl,
            }
        )
    damage_points = _damage_curve_points(study)
    damage_front = damage_frontier(damage_points)
    damage_keys = {(point.method, point.file_nbytes, point.damage) for point in damage_front}
    return {
        "additivity": _additivity_summary(study.additivity),
        "artifacts": {
            "additivity_png": "additivity.png",
            "additivity_svg": "additivity.svg",
            "damage_pareto_png": "damage_pareto.png",
            "damage_pareto_svg": "damage_pareto.svg",
            "heatmap_png": "heatmap.png",
            "heatmap_svg": "heatmap.svg",
            "pareto_png": "pareto.png",
            "pareto_svg": "pareto.svg",
            "report_md": "REPORT.md",
            "summary_json": "report_summary.json",
        },
        "damage": {"largest_unit_damage": _largest_damage(study.damage)},
        "floor": _floor_summary(study.points),
        "greedy_gap": _greedy_gaps(study.points),
        "heatmap": {
            "budgets": _heatmap_budgets(study.points),
            "methods": _heatmap_methods(study.points),
        },
        "ignored": list(study.ignored),
        "inputs": list(study.inputs),
        "damage_pareto": {
            "frontier": [
                {
                    "damage": point.damage,
                    "file_nbytes": point.file_nbytes,
                    "method": point.method,
                }
                for point in damage_front
            ],
            "points": [
                {
                    "damage": point.damage,
                    "file_nbytes": point.file_nbytes,
                    "method": point.method,
                    "on_frontier": (point.method, point.file_nbytes, point.damage) in damage_keys,
                    "series": point.series,
                }
                for point in sorted(damage_points, key=lambda item: (item.file_nbytes, item.damage, item.method))
            ],
        },
        "pareto": {
            "frontier": [
                {
                    "damage": point.damage,
                    "file_nbytes": point.file_nbytes,
                    "method": point.method,
                    "wikitext2_ppl": point.wikitext2_ppl,
                }
                for point in frontier
            ],
            "points": listed,
        },
        "schema": REPORT_SCHEMA,
        "uniform_unspent": _unspent_rows(study.points),
    }


def baseline_record(
    method: str,
    file_size: int | None,
    perplexity: float | None,
    nll: float | None,
    tokens: int | None,
    notes: str,
    n_parameters: int,
) -> dict[str, object]:
    bits = None if file_size is None else bits_per_param_effective(file_size, n_parameters)
    return {
        "bits_per_param_effective": bits,
        "file_nbytes": file_size,
        "method": method,
        "nll": nll,
        "notes": notes,
        "tokens": tokens,
        "wikitext2_ppl": perplexity,
    }


def _validate_record(
    record: object,
    method: str,
    dry_run: bool,
    spec: ModelSpec,
    n_parameters: int,
) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{method} is not an object")
    if set(record) != set(BASELINE_FIELDS):
        missing = sorted(set(BASELINE_FIELDS) - set(record))
        extra = sorted(set(record) - set(BASELINE_FIELDS))
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing))
        if extra:
            detail.append("unexpected " + ", ".join(extra))
        raise ValueError(f"{method} fields are wrong: " + "; ".join(detail))
    if record["method"] != method:
        raise ValueError(f"record method is {record['method']}, expected {method}")
    if not isinstance(record["notes"], str) or not record["notes"]:
        raise ValueError(f"{method} notes must be a non-empty string")
    file_size = record["file_nbytes"]
    if file_size is not None and (isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0):
        raise ValueError(f"{method} file_nbytes must be a non-negative integer or null")
    bits = record["bits_per_param_effective"]
    if file_size is None:
        if bits is not None:
            raise ValueError(f"{method} bits_per_param_effective must be null when file_nbytes is null")
    else:
        expected_bits = bits_per_param_effective(file_size, n_parameters)
        if not _is_real(bits) or not math.isclose(float(bits), expected_bits, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{method} bits_per_param_effective does not match the file size")
    perplexity = record["wikitext2_ppl"]
    nll = record["nll"]
    tokens = record["tokens"]
    if perplexity is not None and not _is_real(perplexity):
        raise ValueError(f"{method} wikitext2_ppl must be a finite number or null")
    if nll is not None and not _is_real(nll):
        raise ValueError(f"{method} nll must be a finite number or null")
    if tokens is not None and (isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0):
        raise ValueError(f"{method} tokens must be a positive integer or null")
    if dry_run:
        if perplexity is not None or nll is not None or tokens is not None:
            raise ValueError(f"{method} dry-run record must leave perplexity, nll, and tokens empty")
        if method.startswith("llama_cpp_") and file_size is not None:
            raise ValueError(f"{method} dry-run record must leave file_nbytes empty")
    if method.startswith("uniform_rtn_"):
        decoder_bits, embedding_bits = _parse_uniform_method(method)
        expected_size = file_nbytes(spec, uniform_allocation(spec, decoder_bits, embedding_bits))
        if dry_run or file_size is not None:
            if file_size != expected_size:
                raise ValueError(f"{method} file_nbytes is {file_size}, Budget is {expected_size}")
    if perplexity is not None and nll is not None and tokens is not None:
        reconstructed = math.exp(float(nll) / tokens)
        if abs(reconstructed - float(perplexity)) > 1e-6 * max(1.0, abs(float(perplexity))):
            raise ValueError(f"{method} perplexity does not match exp(nll / tokens)")


def _parse_uniform_method(method: str) -> tuple[int, int]:
    prefix = "uniform_rtn_"
    if not method.startswith(prefix):
        raise ValueError(f"{method} is not a uniform rung")
    decoder_text, embedding_text = method[len(prefix) :].split("_", 1)
    return int(decoder_text), int(embedding_text)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _number(value: object) -> float | None:
    if not _is_real(value):
        return None
    return float(value)


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _classify(name: str, data: object) -> ResultKind | None:
    if isinstance(data, dict):
        explicit = _explicit_kind(data.get("kind", data.get("schema")))
        if explicit is not None and _payload(explicit, data):
            return explicit
    hinted = _filename_kind(name)
    if hinted is not None and _payload(hinted, data):
        return hinted
    for kind in ("baselines", "additivity", "damage", "sweep"):
        if _payload(kind, data):
            return kind
    return None


def _explicit_kind(value: object) -> ResultKind | None:
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if lowered in {"baselines", SCHEMA}:
        return "baselines"
    if "additiv" in lowered:
        return "additivity"
    if "damage" in lowered:
        return "damage"
    if "sweep" in lowered or lowered == "budget":
        return "sweep"
    return None


def _filename_kind(name: str) -> ResultKind | None:
    lowered = name.lower()
    if "baseline" in lowered:
        return "baselines"
    if "additiv" in lowered:
        return "additivity"
    if "damage" in lowered:
        return "damage"
    if "sweep" in lowered or "budget" in lowered:
        return "sweep"
    return None


def _payload(kind: ResultKind, data: object) -> list[object]:
    if kind == "baselines":
        return _baseline_rows(data)
    if kind == "additivity":
        return _additivity_rows(data)
    if kind == "damage":
        return _damage_rows(data)
    if kind == "sweep":
        return _sweep_rows(data)
    return _unreachable(kind)


def _baseline_rows(data: object) -> list[dict[str, object]]:
    rows = _named_lists(data, ("records", "results"))
    kept: list[dict[str, object]] = []
    for row in rows:
        method = row.get("method")
        if not isinstance(method, str) or "file_nbytes" not in row:
            continue
        if "notes" in row or method.startswith("uniform_rtn_") or method.startswith("llama_cpp_"):
            kept.append(row)
    return kept


def _additivity_rows(data: object) -> list[AdditivityRow]:
    if not isinstance(data, dict):
        return []
    rows: list[AdditivityRow] = []
    for key in ("calibration", "held-out", "held_out"):
        nested = data.get(key)
        if isinstance(nested, list):
            rows.extend(_coerce_additivity(nested, key))
    for key in ("rows", "records", "samples"):
        nested = data.get(key)
        if isinstance(nested, list):
            rows.extend(_coerce_additivity(nested, data.get("split")))
    return rows


def _coerce_additivity(rows: list[object], default_split: object) -> list[AdditivityRow]:
    kept: list[AdditivityRow] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if "allocation" in row and "method" in row:
            continue
        # The experiment stores both splits together for each sampled Allocation.
        predicted = _number(row.get("predicted_kl"))
        if predicted is not None:
            calibration = _number(row.get("measured_kl"))
            held_out = _number(row.get("held_out_kl"))
            ppl = _number(row.get("perplexity"))
            if calibration is not None:
                kept.append(AdditivityRow("calibration", predicted, calibration, None))
            if held_out is not None or ppl is not None:
                kept.append(AdditivityRow("held-out", predicted, held_out, ppl))
            continue
        predicted = _number(row.get("predicted_sum", row.get("sum_unit_damage")))
        measured = _number(row.get("measured_kl", row.get("damage", row.get("measured_damage"))))
        perplexity = _number(row.get("measured_ppl", row.get("wikitext2_ppl", row.get("ppl"))))
        if predicted is None or (measured is None and perplexity is None):
            continue
        split_value = row.get("split", row.get("text", default_split))
        kept.append(
            AdditivityRow(
                split=_normalize_split(split_value),
                predicted_sum=predicted,
                measured_kl=measured,
                measured_ppl=perplexity,
            )
        )
    return kept


def _damage_rows(data: object) -> list[DamageRow]:
    if not isinstance(data, dict):
        return []
    rows: list[DamageRow] = []
    table = data.get("damage")
    if isinstance(table, dict):
        rows.extend(_damage_from_map(table))
    units = data.get("units")
    if isinstance(units, dict):
        rows.extend(_damage_from_map(units))
    for key in ("rows", "records"):
        nested = data.get(key)
        if isinstance(nested, list):
            rows.extend(_damage_from_list(nested))
    if isinstance(units, list):
        rows.extend(_damage_from_list(units))
    return rows


def _damage_from_list(rows: list[object]) -> list[DamageRow]:
    kept: list[DamageRow] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("name", row.get("unit"))
        if isinstance(name, str) and _is_unit_name(name) and isinstance(row.get("widths"), list):
            for entry in row["widths"]:
                if not isinstance(entry, dict):
                    continue
                bits = _whole(entry.get("bits"))
                kl = _number(entry.get("kl"))
                if bits is not None and kl is not None:
                    kept.append(DamageRow(name, bits, kl, _number(entry.get("squared_error"))))
            continue
        bits = _whole(row.get("bits"))
        damage = _number(row.get("unit_damage", row.get("damage")))
        if not isinstance(name, str) or bits is None or damage is None:
            continue
        if not _is_unit_name(name):
            continue
        kept.append(
            DamageRow(
                name=name,
                bits=bits,
                unit_damage=damage,
                layer_output_error=_number(row.get("layer_output_error", row.get("proxy"))),
            )
        )
    return kept


def _damage_from_map(table: Mapping[object, object]) -> list[DamageRow]:
    kept: list[DamageRow] = []
    for name, widths in table.items():
        if not isinstance(name, str) or not _is_unit_name(name) or not isinstance(widths, dict):
            continue
        for bits_text, damage in widths.items():
            bits = _bit_key(bits_text)
            value = _number(damage)
            if bits is None or value is None:
                continue
            kept.append(DamageRow(name=name, bits=bits, unit_damage=value, layer_output_error=None))
    return kept


def _sweep_rows(data: object) -> list[dict[str, object]]:
    kept: list[dict[str, object]] = []
    for row in _named_lists(data, ("points", "records", "results")):
        if not isinstance(row.get("method"), str):
            floor = row.get("kind") == "fp16_floor"
            for method in (("uniform",) if floor else ("exact", "greedy", "uniform")):
                result = row.get(method)
                if isinstance(result, dict) and _whole(row.get("budget")) is not None:
                    kept.append({
                        **result,
                        "method": uniform_method(16, 16) if floor else method,
                        "budget": row["budget"],
                    })
            continue
        size = _whole(row.get("file_nbytes", row.get("file_bytes", row.get("st_size"))))
        budget = _whole(row.get("budget", row.get("budget_bytes")))
        if size is None and budget is None:
            continue
        payload_keys = (
            "allocation",
            "wikitext2_ppl",
            "perplexity",
            "ppl",
            "damage",
            "sum_unit_damage",
            "objective",
        )
        if not any(key in row for key in payload_keys):
            continue
        kept.append(row)
    return kept


def _named_lists(data: object, keys: tuple[str, ...]) -> list[dict[str, object]]:
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if not isinstance(data, dict):
        return []
    rows: list[dict[str, object]] = []
    for key in keys:
        nested = data.get(key)
        if isinstance(nested, list):
            rows.extend(row for row in nested if isinstance(row, dict))
    return rows


def _points_from_baselines(data: object, source: str) -> list[EvalPoint]:
    return [_eval_point(row, source) for row in _baseline_rows(data)]


def _points_from_sweep(data: object, source: str) -> list[EvalPoint]:
    return [_eval_point(row, source) for row in _sweep_rows(data)]


def _eval_point(row: Mapping[str, object], source: str) -> EvalPoint:
    method = str(row["method"])
    file_size = _whole(row.get("file_nbytes"))
    if file_size is None:
        file_size = _whole(row.get("file_bytes"))
    if file_size is None:
        file_size = _whole(row.get("st_size"))
    allocation = _allocation(row.get("allocation"))
    if allocation is None:
        allocation = _allocation(row.get("bits"))
    return EvalPoint(
        method=method,
        series=series_for(method),
        file_nbytes=file_size,
        budget=_whole(row.get("budget", row.get("budget_bytes"))),
        unspent_bytes=_whole(row.get("unspent_bytes")),
        wikitext2_ppl=_number(row.get("wikitext2_ppl", row.get("perplexity", row.get("ppl")))),
        damage=_number(row.get("damage", row.get("held_out_kl", row.get("measured_kl")))),
        sum_unit_damage=_number(row.get("sum_unit_damage", row.get("predicted_sum", row.get("predicted_kl", row.get("objective"))))),
        allocation=None if series_for(method) == "floor" else allocation,
        source=source,
    )


def _allocation(value: object) -> tuple[tuple[str, int], ...] | None:
    if isinstance(value, list):
        mapped = {}
        for entry in value:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                return None
            mapped[entry["name"]] = entry.get("bits")
        value = mapped
    if not isinstance(value, dict) or not value:
        return None
    pairs: list[tuple[str, int]] = []
    for name, bits in value.items():
        width = _whole(bits)
        if not isinstance(name, str) or width is None:
            return None
        pairs.append((name, width))
    pairs.sort()
    return tuple(pairs)


def _is_unit_name(name: str) -> bool:
    return name == EMBEDDING_NAME or _UNIT_NAME.match(name) is not None


def _normalize_split(value: object) -> str:
    if not isinstance(value, str) or not value:
        return "held-out"
    text = value.lower().replace("_", "-")
    if "calib" in text or text == "c4":
        return "calibration"
    if "held" in text or "wikitext" in text or text == "test":
        return "held-out"
    return text


def _pareto_points(study: Study) -> list[ParetoPoint]:
    points: list[ParetoPoint] = []
    seen: set[tuple[str, int, float]] = set()
    # A sweep may repeat a baseline measurement with held-out KL attached.
    for point in sorted(study.points, key=lambda point: point.damage is None):
        if point.file_nbytes is None or point.wikitext2_ppl is None:
            continue
        # The sweep calls each shared rung "uniform", while the baseline
        # names the widths. Keep the row with measured held-out KL.
        method = "uniform" if point.series == "uniform" else point.method
        key = (method, point.file_nbytes, point.wikitext2_ppl)
        if key in seen:
            continue
        seen.add(key)
        points.append(
            ParetoPoint(
                method=point.method,
                series=point.series,
                file_nbytes=point.file_nbytes,
                wikitext2_ppl=point.wikitext2_ppl,
                damage=point.damage,
            )
        )
    return points


def _damage_curve_points(study: Study) -> list[DamageCurvePoint]:
    """Held-out KL against file size. llama.cpp k-quants stay off this curve."""

    points: list[DamageCurvePoint] = []
    seen: set[tuple[str, int, float]] = set()
    for point in study.points:
        if point.series == "kquant" or point.file_nbytes is None or point.damage is None:
            continue
        key = (point.method, point.file_nbytes, point.damage)
        if key in seen:
            continue
        seen.add(key)
        points.append(
            DamageCurvePoint(
                method=point.method,
                series=point.series,
                file_nbytes=point.file_nbytes,
                damage=point.damage,
            )
        )
    return points


def _floor_summary(points: Sequence[EvalPoint]) -> dict[str, object] | None:
    floors = [point for point in points if point.series == "floor" and point.file_nbytes is not None]
    if not floors:
        return None
    chosen = min(floors, key=lambda p: (p.damage is None, p.wikitext2_ppl is None, p.method != uniform_method(16, 16)))
    return {
        "damage": chosen.damage,
        "file_nbytes": chosen.file_nbytes,
        "method": chosen.method,
        "wikitext2_ppl": chosen.wikitext2_ppl,
    }


def _unspent_rows(points: Sequence[EvalPoint]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for point in points:
        if point.series != "uniform" or point.unspent_bytes is None or point.budget is None or point.file_nbytes is None:
            continue
        rows.append(
            {
                "budget": point.budget,
                "file_nbytes": point.file_nbytes,
                "method": point.method,
                "unspent_bytes": point.unspent_bytes,
            }
        )
    rows.sort(key=lambda row: (int(row["budget"]), str(row["method"]), int(row["file_nbytes"])))
    return rows


def _greedy_gaps(points: Sequence[EvalPoint]) -> list[dict[str, object]]:
    exact: dict[int, float] = {}
    greedy: dict[int, float] = {}
    for point in points:
        if point.sum_unit_damage is None:
            continue
        key = point.budget if point.budget is not None else point.file_nbytes
        if key is None:
            continue
        if point.series == "exact":
            exact[key] = point.sum_unit_damage
        elif point.series == "greedy":
            greedy[key] = point.sum_unit_damage
    gaps: list[dict[str, object]] = []
    for budget in sorted(set(exact) & set(greedy)):
        gaps.append(
            {
                "budget": budget,
                "exact": exact[budget],
                "gap": greedy[budget] - exact[budget],
                "greedy": greedy[budget],
            }
        )
    return gaps


def _largest_damage(rows: Sequence[DamageRow]) -> dict[str, object] | None:
    if not rows:
        return None
    chosen = min(rows, key=lambda row: (-row.unit_damage, row.name, row.bits))
    payload: dict[str, object] = {
        "bits": chosen.bits,
        "name": chosen.name,
        "unit_damage": chosen.unit_damage,
    }
    if chosen.layer_output_error is not None:
        payload["layer_output_error"] = chosen.layer_output_error
    return payload


def _additivity_summary(rows: Sequence[AdditivityRow]) -> dict[str, object]:
    splits = sorted({row.split for row in rows})
    summary: dict[str, object] = {}
    for split in splits:
        group = [row for row in rows if row.split == split]
        summary[split] = {
            "n": len(group),
            "predicted_sum_vs_measured_kl": _pair_correlation(
                [row.predicted_sum for row in group if row.measured_kl is not None],
                [row.measured_kl for row in group if row.measured_kl is not None],
            ),
            "predicted_sum_vs_measured_ppl": _pair_correlation(
                [row.predicted_sum for row in group if row.measured_ppl is not None],
                [row.measured_ppl for row in group if row.measured_ppl is not None],
            ),
        }
    return summary


def _pair_correlation(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    if len(xs) != len(ys):
        raise RuntimeError("correlation pairs were filtered out of step")
    return {"pearson": pearson(xs, ys), "spearman": spearman(xs, ys)}


def _heatmap_budgets(points: Sequence[EvalPoint]) -> list[int]:
    budgets = {
        point.budget if point.budget is not None else point.file_nbytes
        for point in points
        if point.allocation and (point.budget is not None or point.file_nbytes is not None)
    }
    return sorted(budget for budget in budgets if budget is not None)


def _heatmap_methods(points: Sequence[EvalPoint]) -> list[str]:
    methods = {point.method for point in points if point.allocation}
    return sorted(methods, key=lambda method: (_method_rank(method), method))


def _method_rank(method: str) -> int:
    series = series_for(method)
    order = {"exact": 0, "greedy": 1, "uniform": 2, "floor": 3, "kquant": 4, "other": 5}
    return order[series]


def _markdown(study: Study, summary: dict[str, object]) -> str:
    lines = [
        "# Allocation report",
        "",
        "The chart plots WikiText-2 perplexity against the Budget, the byte length of the whole serialized file. "
        "Damage is held-out token KL from the Reference and is listed beside perplexity. "
        "llama.cpp k-quants are on the perplexity chart only.",
        "",
        "## Pareto",
        "",
        "![Perplexity versus whole-file bytes](pareto.svg)",
        "",
        _pareto_table(summary),
        "",
        _floor_line(summary),
        "",
        "## Damage Pareto",
        "",
        "Damage is held-out token KL from the Reference, plotted against the same whole-file bytes. "
        "llama.cpp k-quants are left off this curve.",
        "",
        "![Held-out KL versus whole-file bytes](damage_pareto.svg)",
        "",
        _damage_table(summary),
        "",
        _gap_line(summary),
        "",
        "## Additivity",
        "",
        "Predicted sum of Unit damages against measured joint KL. "
        "Pearson and Spearman correlations are reported for calibration text and for held-out text.",
        "",
        _additivity_table(summary),
        "",
        "![Predicted and measured joint KL](additivity.svg)",
        "",
        "## Heatmap",
        "",
        "Each cell is the bit-width of one decoder Unit. The Embedding is its own row. "
        "Panels are the Allocations that named a Budget.",
        "",
        _heatmap_line(summary),
        "",
        "[Open the full-size bit-width heatmap](heatmap.svg)",
        "",
        "## Unit damage",
        "",
        "Unit damage is the mean per-token KL on calibration text with one Unit quantized. "
        "Layer-output error is the Proxy. It is not Damage.",
        "",
        _damage_line(summary),
        "",
        "## Uniform bytes left unspent",
        "",
        "A uniform Allocation leaves bytes unspent when the next shared width does not fit the Budget.",
        "",
        _unspent_table(summary),
        "",
        "## Inputs",
        "",
        _inputs_line(study),
        "",
    ]
    return "\n".join(lines)


def _pareto_table(summary: Mapping[str, object]) -> str:
    pareto = summary["pareto"]
    if not isinstance(pareto, dict):
        return "No perplexity points."
    points = pareto.get("points")
    if not isinstance(points, list) or not points:
        return "No WikiText-2 perplexity points were in the result files."
    lines = [
        "| method | series | file_nbytes | WikiText-2 perplexity | Damage | frontier |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for point in points:
        if not isinstance(point, dict):
            continue
        mark = "yes" if point.get("on_frontier") else ""
        lines.append(
            f"| {point['method']} | {point['series']} | {point['file_nbytes']} | "
            f"{_format_float(point.get('wikitext2_ppl'))} | {_format_float(point.get('damage'))} | {mark} |"
        )
    return "\n".join(lines)


def _damage_table(summary: Mapping[str, object]) -> str:
    curve = summary.get("damage_pareto")
    if not isinstance(curve, dict):
        return "No Damage points."
    points = curve.get("points")
    if not isinstance(points, list) or not points:
        return "No Allocation in these files has held-out Damage."
    lines = [
        "| method | series | file_nbytes | Damage | frontier |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for point in points:
        if not isinstance(point, dict):
            continue
        mark = "yes" if point.get("on_frontier") else ""
        lines.append(
            f"| {point['method']} | {point['series']} | {point['file_nbytes']} | "
            f"{_format_float(point.get('damage'))} | {mark} |"
        )
    return "\n".join(lines)


def _floor_line(summary: Mapping[str, object]) -> str:
    floor = summary.get("floor")
    if not isinstance(floor, dict):
        return "The fp16 floor was not in the result files."
    perplexity = floor.get("wikitext2_ppl")
    scored = "unscored" if perplexity is None else f"WikiText-2 perplexity {_format_float(perplexity)}"
    if floor.get("damage") is not None:
        scored += f", Damage {_format_float(floor['damage'])}"
    return f"The fp16 floor is `{floor['method']}` at {floor['file_nbytes']} bytes, {scored}."


def _gap_line(summary: Mapping[str, object]) -> str:
    gaps = summary.get("greedy_gap")
    if not isinstance(gaps, list) or not gaps:
        return "No Budget in these files has both an exact sum and a greedy sum."
    lines = ["Greedy gap is the exact Allocation's summed Unit damage subtracted from the greedy sum."]
    for gap in gaps:
        if not isinstance(gap, dict):
            continue
        lines.append(
            f"- Budget {gap['budget']}: greedy {_format_float(gap['greedy'])} "
            f"minus exact {_format_float(gap['exact'])} is {_format_float(gap['gap'])}."
        )
    return "\n".join(lines)


def _additivity_table(summary: Mapping[str, object]) -> str:
    table = summary.get("additivity")
    if not isinstance(table, dict) or not table:
        return "No additivity rows were in the result files."
    lines = [
        "| split | n | KL Pearson | KL Spearman | PPL Pearson | PPL Spearman |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in sorted(table):
        group = table[split]
        if not isinstance(group, dict):
            continue
        kl = group["predicted_sum_vs_measured_kl"]
        ppl = group["predicted_sum_vs_measured_ppl"]
        lines.append(
            f"| {split} | {group['n']} | {_corr(kl, 'pearson')} | {_corr(kl, 'spearman')} | "
            f"{_corr(ppl, 'pearson')} | {_corr(ppl, 'spearman')} |"
        )
    return "\n".join(lines)


def _corr(group: object, key: str) -> str:
    if not isinstance(group, dict):
        return "n/a"
    value = group.get(key)
    if value is None:
        return "n/a"
    return _format_float(value)


def _heatmap_line(summary: Mapping[str, object]) -> str:
    heatmap = summary.get("heatmap")
    if not isinstance(heatmap, dict):
        return "No Allocation heatmap was drawn."
    methods = heatmap.get("methods")
    budgets = heatmap.get("budgets")
    if not isinstance(methods, list) or not methods:
        return "No Allocation named its Units, so the heatmap is empty."
    method_text = ", ".join(str(method) for method in methods)
    budget_text = ", ".join(str(budget) for budget in budgets) if isinstance(budgets, list) else ""
    sentence = f"Methods: {method_text}. Budgets: {budget_text}."
    if isinstance(budgets, list) and [int(budget) for budget in budgets] == list(sweep_budgets()):
        sentence += " These are the ten Budgets from the 2-bit file to the 8-bit file."
    return sentence


def _damage_line(summary: Mapping[str, object]) -> str:
    damage = summary.get("damage")
    if not isinstance(damage, dict):
        return "No Unit damage table was in the result files."
    largest = damage.get("largest_unit_damage")
    if not isinstance(largest, dict):
        return "No Unit damage table was in the result files."
    return (
        f"The largest Unit damage is {_format_float(largest['unit_damage'])} at {largest['bits']} "
        f"{'bit' if largest['bits'] == 1 else 'bits'} "
        f"on `{largest['name']}`."
    )


def _unspent_table(summary: Mapping[str, object]) -> str:
    rows = summary.get("uniform_unspent")
    if not isinstance(rows, list) or not rows:
        return "No uniform Allocation in these files records unspent bytes."
    lines = [
        "| method | budget | file_nbytes | unspent_bytes |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        if not isinstance(row, dict):
            continue
        lines.append(
            f"| {row['method']} | {row['budget']} | {row['file_nbytes']} | {row['unspent_bytes']} |"
        )
    return "\n".join(lines)


def _inputs_line(study: Study) -> str:
    used = ", ".join(study.inputs) if study.inputs else "none"
    skipped = ", ".join(study.ignored) if study.ignored else "none"
    return f"Read: {used}. Ignored: {skipped}."


def _format_float(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.6f}"


def _pareto_svg(points: Sequence[ParetoPoint], frontier: Sequence[ParetoPoint]) -> str:
    return _curve_svg(
        points,
        frontier,
        title="WikiText-2 perplexity vs whole-file bytes",
        ylabel="WikiText-2 perplexity",
        empty="No perplexity points",
        curve="perplexity",
        y_of=lambda point: point.wikitext2_ppl,
    )


def _damage_svg(points: Sequence[DamageCurvePoint], frontier: Sequence[DamageCurvePoint]) -> str:
    return _curve_svg(
        points,
        frontier,
        title="Damage vs whole-file bytes",
        ylabel="Damage",
        empty="No Damage points",
        curve="damage",
        y_of=lambda point: point.damage,
    )


def _chart_guides(xs, ys, legend: Mapping[str, str], *, log_y=False) -> list[str]:
    """Numeric scales and a color key shared by the three SVG scatter plots."""
    body = ["<g font-family='sans-serif' font-size='11' fill='#334155'>"]
    for index, (name, color) in enumerate(legend.items()):
        x = 480 + (index - len(legend) / 2) * 114
        body.append(f"<circle cx='{x}' cy='50' r='5' fill='{color}'/>")
        body.append(f"<text x='{x + 10}' y='54'>{_xml(name)}</text>")
    x_min, x_max = _bounds(xs)
    y_min, y_max = _bounds(ys)
    for step in range(6):
        x = 100 + 160 * step
        y = 490 - 82 * step
        xtick = x_min + (x_max - x_min) * step / 5
        ytick = y_min + (y_max - y_min) * step / 5
        if log_y:
            ytick = 10 ** ytick
        body.extend([
            f"<path d='M100 {y}H900 M{x} 80V490' stroke='#e2e8f0'/>",
            f"<text x='{x}' y='510' text-anchor='middle'>{xtick:.5g}</text>",
            f"<text x='90' y='{y + 4}' text-anchor='end'>{ytick:.4g}</text>",
        ])
    body.append("<path d='M100 80V490H900' fill='none' stroke='#475569'/></g>")
    return body


def _curve_svg(points, frontier, *, title: str, ylabel: str, empty: str, curve: str, y_of) -> str:
    width, height = 960, 560
    ys = [y_of(point) for point in points]
    log_y = bool(ys) and min(ys) > 0 and max(ys) > 100 * min(ys)
    if log_y:
        ylabel += " (log scale)"
    def ordinate(point):
        return math.log10(y_of(point)) if log_y else y_of(point)
    body = [
        f"<text x='480' y='28' text-anchor='middle' font-family='sans-serif' font-size='16'>{_xml(title)}</text>",
        "<text x='480' y='548' text-anchor='middle' font-family='sans-serif' font-size='13'>whole-file bytes</text>",
        f"<text x='18' y='300' text-anchor='middle' font-family='sans-serif' font-size='13' "
        f"transform='rotate(-90 18 300)'>{_xml(ylabel)}</text>",
    ]
    if not points:
        body.append(
            f"<text x='480' y='280' text-anchor='middle' font-family='sans-serif' font-size='14'>{_xml(empty)}</text>"
        )
        return _svg(width, height, body)
    xs = [point.file_nbytes for point in points]
    ys = [ordinate(point) for point in points]
    x_of, y_pos = _scales(xs, ys, 100, 900, 80, 490)
    series = {point.series for point in points}
    body.extend(_chart_guides(xs, ys, {key: value for key, value in _SERIES_COLOR.items() if key in series}, log_y=log_y))
    if len(frontier) >= 2:
        polyline = " ".join(f"{x_of(point.file_nbytes):.2f},{y_pos(ordinate(point)):.2f}" for point in frontier)
        body.append(
            f"<polyline data-role='frontier' data-curve='{curve}' fill='none' stroke='#222' "
            f"stroke-width='1.5' points='{polyline}'/>"
        )
    for point in points:
        color = _series_color(point.series)
        body.append(
            f'<circle data-series="{point.series}" data-curve="{curve}" data-method="{_xml(point.method)}" '
            f"cx='{x_of(point.file_nbytes):.2f}' cy='{y_pos(ordinate(point)):.2f}' r='5' fill='{color}'>"
            f"<title>{_xml(point.method)}, {point.file_nbytes:,} bytes, {y_of(point):.6g}</title></circle>"
        )
    return _svg(width, height, body)


def _heatmap_svg(points: Sequence[EvalPoint]) -> str:
    panels = _heatmap_panels(points)
    cell = 22
    label = 88
    panel_width = label + len(PROJECTION_ORDER) * cell + 16
    panel_height = 78 + cell * 4
    if panels:
        layers = _layer_indexes(panels)
        panel_height = 78 + cell * (len(layers) + 1)
    columns = min(5, max(1, len(panels)))
    width = max(620, 24 + columns * panel_width)
    height = 48 + max(1, math.ceil(len(panels) / columns)) * panel_height
    body = [
        "<text x='16' y='28' font-family='sans-serif' font-size='16'>Bit-width by Unit</text>",
    ]
    if not panels:
        body.append(
            "<text x='16' y='64' font-family='sans-serif' font-size='14'>No Allocation named its Units</text>"
        )
        return _svg(width, max(height, 120), body)
    for i, (bits, color) in enumerate(_BIT_COLOR.items()):
        x = 205 + i * 76
        body.append(f"<rect x='{x}' y='16' width='13' height='13' fill='{color}'/>")
        body.append(f"<text x='{x + 18}' y='28' font-family='sans-serif' font-size='12'>{bits} bit</text>")
    layers = _layer_indexes(panels)
    for index, (method, budget, allocation) in enumerate(panels):
        origin_x = 16 + (index % columns) * panel_width
        origin_y = 48 + (index // columns) * panel_height
        body.append(
            f"<text x='{origin_x}' y='{origin_y + 16}' font-family='sans-serif' font-size='13'>"
            f"{_xml(method)} budget {budget}</text>"
        )
        header_y = origin_y + 36
        for column, projection in enumerate(PROJECTION_ORDER):
            label_text = projection.rsplit(".", 1)[-1].removesuffix("_proj")
            x = origin_x + label + column * cell
            body.append(
                f"<text x='{x}' y='{header_y}' font-family='sans-serif' font-size='9'>{_xml(label_text)}</text>"
            )
        assigned = dict(allocation)
        body.append(
            f"<text x='{origin_x}' y='{header_y + cell}' font-family='sans-serif' font-size='11'>Embedding</text>"
        )
        embedding_bits = assigned.get(EMBEDDING_NAME)
        if embedding_bits is not None:
            body.append(
                _cell(
                    origin_x + label,
                    header_y + 8,
                    cell,
                    method,
                    budget,
                    EMBEDDING_NAME,
                    embedding_bits,
                )
            )
        for row, layer in enumerate(layers):
            y = header_y + 8 + (row + 1) * cell
            body.append(
                f"<text x='{origin_x}' y='{y + 14}' font-family='sans-serif' font-size='11'>layer {layer}</text>"
            )
            for column, projection in enumerate(PROJECTION_ORDER):
                name = f"model.layers.{layer}.{projection}.weight"
                bits = assigned.get(name)
                if bits is None:
                    continue
                body.append(_cell(origin_x + label + column * cell, y, cell, method, budget, name, bits))
    return _svg(width, height, body)


def _cell(x: int, y: int, cell: int, method: str, budget: int, name: str, bits: int) -> str:
    color = _BIT_COLOR.get(bits, "#bbbbbb")
    return (
        f'<rect data-method="{_xml(method)}" data-bits="{bits}" data-budget="{budget}" '
        f'data-unit="{_xml(name)}" x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" fill="{color}"/>'
    )


def _additivity_svg(rows: Sequence[AdditivityRow]) -> str:
    width, height = 960, 560
    usable = [row for row in rows if row.measured_kl is not None]
    body = [
        "<text x='480' y='28' text-anchor='middle' font-family='sans-serif' font-size='16'>"
        "Predicted Unit-damage sum vs measured KL</text>",
    ]
    if not usable:
        body.append(
            "<text x='480' y='280' text-anchor='middle' font-family='sans-serif' font-size='14'>No additivity rows</text>"
        )
        return _svg(width, height, body)
    xs = [row.predicted_sum for row in usable]
    ys = [float(row.measured_kl) for row in usable]
    x_of, y_of = _scales(xs, ys, 100, 900, 80, 490)
    colors = {row.split: "#1f4e79" if row.split == "held-out" else "#b85c38" for row in usable}
    body.extend(_chart_guides(xs, ys, colors))
    body.append("<text x='480' y='548' text-anchor='middle' font-family='sans-serif'>Sum of Unit damages</text>")
    body.append("<text transform='translate(18 285) rotate(-90)' text-anchor='middle' font-family='sans-serif'>Measured KL</text>")
    for row in usable:
        if row.measured_kl is None:
            continue
        color = colors[row.split]
        body.append(
            f'<circle data-split="{_xml(row.split)}" cx="{x_of(row.predicted_sum):.2f}" '
            f"cy='{y_of(row.measured_kl):.2f}' r='5' fill='{color}'/>"
        )
    return _svg(width, height, body)


def _heatmap_panels(
    points: Sequence[EvalPoint],
) -> list[tuple[str, int, tuple[tuple[str, int], ...]]]:
    panels: list[tuple[str, int, tuple[tuple[str, int], ...]]] = []
    for point in points:
        if point.allocation is None:
            continue
        budget = point.budget if point.budget is not None else point.file_nbytes
        if budget is None:
            continue
        panels.append((point.method, budget, point.allocation))
    panels.sort(key=lambda panel: (_method_rank(panel[0]), panel[1], panel[0]))
    return panels


def heatmap_layout(points: Sequence[EvalPoint]) -> list[dict[str, object]]:
    """One matrix per Allocation panel.

    Row 0 is the Embedding, stored in the first column. Later rows are decoder
    layers in order, one cell per projection. A missing Unit is ``None``, not 0.
    """

    panels = _heatmap_panels(points)
    layers = _layer_indexes(panels)
    layout: list[dict[str, object]] = []
    width = len(PROJECTION_ORDER)
    for method, budget, allocation in panels:
        assigned = dict(allocation)
        matrix: list[list[int | None]] = [[assigned.get(EMBEDDING_NAME)] + [None] * (width - 1)]
        for layer in layers:
            matrix.append(
                [
                    assigned.get(f"model.layers.{layer}.{projection}.weight")
                    for projection in PROJECTION_ORDER
                ]
            )
        layout.append({"budget": budget, "layers": layers, "matrix": matrix, "method": method})
    return layout


def _layer_indexes(panels: Sequence[tuple[str, int, tuple[tuple[str, int], ...]]]) -> list[int]:
    layers: set[int] = set()
    for _method, _budget, allocation in panels:
        for name, _bits in allocation:
            match = _UNIT_NAME.match(name)
            if match is not None:
                layers.add(int(match.group(1)))
    return sorted(layers)


def _scales(
    xs: Sequence[float],
    ys: Sequence[float],
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> tuple[object, object]:
    x_low, x_high = _bounds(xs)
    y_low, y_high = _bounds(ys)

    def x_of(value: float) -> float:
        return left + (value - x_low) / (x_high - x_low) * (right - left)

    def y_of(value: float) -> float:
        return bottom - (value - y_low) / (y_high - y_low) * (bottom - top)

    return x_of, y_of


def _bounds(values: Sequence[float]) -> tuple[float, float]:
    low = float(min(values))
    high = float(max(values))
    if low == high:
        pad = 1.0 if low == 0.0 else abs(low) * 0.05
        return low - pad, high + pad
    pad = (high - low) * 0.05
    return low - pad, high + pad


def _series_color(series: SeriesName) -> str:
    if series == "exact":
        return _SERIES_COLOR["exact"]
    if series == "greedy":
        return _SERIES_COLOR["greedy"]
    if series == "uniform":
        return _SERIES_COLOR["uniform"]
    if series == "kquant":
        return _SERIES_COLOR["kquant"]
    if series == "floor":
        return _SERIES_COLOR["floor"]
    if series == "other":
        return _SERIES_COLOR["other"]
    return _unreachable(series)


def _svg(width: int, height: int, body: list[str]) -> str:
    rows = [
        "<?xml version='1.0' encoding='UTF-8'?>",
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
        *body,
        "</svg>",
        "",
    ]
    return "\n".join(rows)


def _xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("'", "&apos;")
        .replace('"', "&quot;")
    )


def _write_pareto_png(path: Path, points: Sequence[ParetoPoint], frontier: Sequence[ParetoPoint]) -> None:
    _write_curve_png(
        path,
        points,
        frontier,
        y_of=lambda point: point.wikitext2_ppl,
        xlabel="whole-file bytes",
        ylabel="WikiText-2 perplexity",
        title="WikiText-2 perplexity vs whole-file bytes",
    )


def _write_damage_png(path: Path, points: Sequence[DamageCurvePoint], frontier: Sequence[DamageCurvePoint]) -> None:
    _write_curve_png(
        path,
        points,
        frontier,
        y_of=lambda point: point.damage,
        xlabel="whole-file bytes",
        ylabel="Damage",
        title="Damage vs whole-file bytes",
    )


def _write_curve_png(path: Path, points, frontier, *, y_of, xlabel: str, ylabel: str, title: str) -> None:
    if plt is not None:
        _mpl_curve(path, points, frontier, y_of=y_of, xlabel=xlabel, ylabel=ylabel, title=title)
        return
    path.write_bytes(
        _raster_scatter(
            [(point.file_nbytes, y_of(point), point.series) for point in points],
            frontier_xy=[(point.file_nbytes, y_of(point)) for point in frontier],
        )
    )


def _write_additivity_png(path: Path, rows: Sequence[AdditivityRow]) -> None:
    usable = [(row.predicted_sum, float(row.measured_kl), row.split) for row in rows if row.measured_kl is not None]
    if plt is not None:
        _mpl_additivity(path, usable)
        return
    path.write_bytes(_raster_scatter([(x, y, split) for x, y, split in usable], frontier_xy=[]))


def _write_heatmap_png(path: Path, points: Sequence[EvalPoint]) -> None:
    if plt is not None:
        _mpl_heatmap(path, points)
        return
    path.write_bytes(_raster_heatmap(points))


def _mpl_curve(path: Path, points, frontier, *, y_of, xlabel: str, ylabel: str, title: str) -> None:
    if plt is None:
        return
    figure, axes = plt.subplots(figsize=(9.6, 5.4), dpi=100)
    for series in ("exact", "greedy", "uniform", "kquant", "floor", "other"):
        group = [point for point in points if point.series == series]
        if not group:
            continue
        axes.scatter(
            [point.file_nbytes for point in group],
            [y_of(point) for point in group],
            label=series,
            c=_series_color(series),
        )
    if len(frontier) >= 2:
        axes.plot(
            [point.file_nbytes for point in frontier],
            [y_of(point) for point in frontier],
            color="#222222",
        )
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.set_title(title)
    figure.tight_layout()
    figure.savefig(path, format="png")
    plt.close(figure)


def _mpl_additivity(path: Path, rows: Sequence[tuple[float, float, str]]) -> None:
    if plt is None:
        return
    figure, axes = plt.subplots(figsize=(9.6, 5.4), dpi=100)
    for split, color in (("held-out", "#1f4e79"), ("calibration", "#b85c38")):
        group = [row for row in rows if row[2] == split]
        if group:
            axes.scatter([row[0] for row in group], [row[1] for row in group], label=split, c=color)
    axes.set_xlabel("predicted sum of Unit damages")
    axes.set_ylabel("measured KL")
    figure.tight_layout()
    figure.savefig(path, format="png")
    plt.close(figure)


def _mpl_heatmap(path: Path, points: Sequence[EvalPoint]) -> None:
    if plt is None:
        return
    layout = heatmap_layout(points)
    count = max(len(layout), 1)
    figure, axes = plt.subplots(1, count, figsize=(max(4.8 * count, 9.6), 5.4), dpi=100, squeeze=False)
    row = axes[0]
    if not layout:
        row[0].set_axis_off()
        row[0].set_title("No Allocation")
    else:
        labels_x = [projection.rsplit(".", 1)[-1] for projection in PROJECTION_ORDER]
        for axis, panel in zip(row, layout, strict=True):
            matrix = panel["matrix"]
            if not isinstance(matrix, list):
                continue
            grid = [[float("nan") if cell is None else float(cell) for cell in line] for line in matrix]
            image = axis.imshow(grid, aspect="auto", vmin=1, vmax=16)
            layers = panel["layers"]
            layer_labels = [f"layer {layer}" for layer in layers] if isinstance(layers, list) else []
            axis.set_title(f"{panel['method']} budget {panel['budget']}")
            axis.set_yticks(list(range(1 + len(layer_labels))))
            axis.set_yticklabels(["Embedding", *layer_labels])
            axis.set_xticks(list(range(len(PROJECTION_ORDER))))
            axis.set_xticklabels(labels_x, rotation=90)
            figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, format="png")
    plt.close(figure)


def _raster_scatter(
    points: Sequence[tuple[float, float, str]],
    frontier_xy: Sequence[tuple[float, float]],
) -> bytes:
    buffer = _blank()
    _axes(buffer)
    if points:
        left, right, top, bottom = 70, 930, 40, 500
        x_of, y_of = _scales([point[0] for point in points], [point[1] for point in points], left, right, top, bottom)
        previous: tuple[int, int] | None = None
        for x_value, y_value in frontier_xy:
            current = (int(x_of(x_value)), int(y_of(y_value)))
            if previous is not None:
                _line(buffer, previous[0], previous[1], current[0], current[1], (30, 30, 30))
            previous = current
        for x_value, y_value, series in points:
            color = _hex_rgb(_series_color(series if series in _SERIES_COLOR else "other"))
            _dot(buffer, int(x_of(x_value)), int(y_of(y_value)), color)
    return _png(buffer)


def _raster_heatmap(points: Sequence[EvalPoint]) -> bytes:
    panels = _heatmap_panels(points)
    layers = _layer_indexes(panels)
    panel_height = 54 + len(layers) * 20
    height = max(_PNG_HEIGHT, panel_height * math.ceil(len(panels) / 4))
    buffer = bytearray(b"\xff" * (_PNG_WIDTH * height * 3))
    for index, (_method, _budget, allocation) in enumerate(panels):
        assigned = dict(allocation)
        origin_x = 20 + (index % 4) * 230
        origin_y = 20 + (index // 4) * panel_height
        embedding = assigned.get(EMBEDDING_NAME)
        if embedding is not None:
            _fill_rect(buffer, origin_x, origin_y, 18, 18, _hex_rgb(_BIT_COLOR.get(embedding, "#bbbbbb")))
        for row, layer in enumerate(layers):
            for column, projection in enumerate(PROJECTION_ORDER):
                bits = assigned.get(f"model.layers.{layer}.{projection}.weight")
                if bits is None:
                    continue
                _fill_rect(
                    buffer,
                    origin_x + column * 20,
                    origin_y + 24 + row * 20,
                    18,
                    18,
                    _hex_rgb(_BIT_COLOR.get(bits, "#bbbbbb")),
                )
    return _png(buffer)


def _blank() -> bytearray:
    return bytearray(b"\xff" * (_PNG_WIDTH * _PNG_HEIGHT * 3))


def _axes(buffer: bytearray) -> None:
    _line(buffer, 70, 40, 70, 500, (20, 20, 20))
    _line(buffer, 70, 500, 930, 500, (20, 20, 20))


def _dot(buffer: bytearray, x: int, y: int, color: tuple[int, int, int]) -> None:
    _fill_rect(buffer, x - 2, y - 2, 5, 5, color)


def _fill_rect(
    buffer: bytearray,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
) -> None:
    for row in range(y, y + height):
        for column in range(x, x + width):
            _pixel(buffer, column, row, color)


def _line(
    buffer: bytearray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    steps = max(abs(x1 - x0), abs(y1 - y0), 1)
    for step in range(steps + 1):
        x = x0 + (x1 - x0) * step // steps
        y = y0 + (y1 - y0) * step // steps
        _pixel(buffer, x, y, color)


def _pixel(buffer: bytearray, x: int, y: int, color: tuple[int, int, int]) -> None:
    if x < 0 or y < 0 or x >= _PNG_WIDTH or y >= len(buffer) // (_PNG_WIDTH * 3):
        return
    offset = (y * _PNG_WIDTH + x) * 3
    buffer[offset : offset + 3] = bytes(color)


def _hex_rgb(color: str) -> tuple[int, int, int]:
    value = color.removeprefix("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _png(buffer: bytearray) -> bytes:
    raw = bytearray()
    stride = _PNG_WIDTH * 3
    height = len(buffer) // stride
    for row in range(height):
        raw.append(0)
        start = row * stride
        raw.extend(buffer[start : start + stride])
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", _PNG_WIDTH, height, 8, 2, 0, 0, 0)) + _chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + _chunk(b"IEND", b"")


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)
