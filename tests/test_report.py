"""Baselines schema, Pareto frontier, additivity correlations, and the report."""

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from bitbudget.serialize import MAGIC, build_file, file_nbytes
from bitbudget.spec import PROJECTION_ORDER, ModelSpec, uniform_allocation

ROOT = Path(__file__).resolve().parents[1]
BASELINES_SCRIPT = ROOT / "scripts" / "run_baselines.py"
TINY = ModelSpec(
    name="tiny",
    n_layers=1,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)


def test_pearson_and_spearman_match_known_relationships() -> None:
    from bitbudget.report import average_ranks, pearson, spearman

    assert pearson([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert pearson([1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert spearman([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 100.0]) == pytest.approx(1.0)
    assert pearson([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 100.0]) < 0.99
    assert average_ranks([10.0, 30.0, 30.0, 40.0]) == [1.0, 2.5, 2.5, 4.0]
    tied = spearman([1.0, 2.0, 2.0], [1.0, 3.0, 2.0])
    assert tied == pytest.approx(pearson([1.0, 2.5, 2.5], [1.0, 3.0, 2.0]))
    assert pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    assert spearman([1.0], [2.0]) is None
    with pytest.raises(ValueError):
        pearson([1.0, 2.0], [1.0])


def test_ten_budgets_run_from_the_two_bit_file_to_the_eight_bit_file() -> None:
    from bitbudget.report import sweep_budgets
    from bitbudget.spec import QWEN_0_5B

    budgets = sweep_budgets()
    assert len(budgets) == 10
    assert budgets == tuple(sorted(set(budgets)))
    assert budgets[0] == file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 2, 4))
    assert budgets[-1] == file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 8, 8))
    assert budgets[-1] > budgets[0]


def test_pareto_frontier_keeps_undominated_files() -> None:
    from bitbudget.report import ParetoPoint, pareto_frontier

    points = [
        ParetoPoint("uniform_rtn_2_4", "uniform", 80, 11.0),
        ParetoPoint("exact", "exact", 100, 10.0),
        ParetoPoint("greedy", "greedy", 100, 12.0),
        ParetoPoint("between", "uniform", 90, 10.5),
        ParetoPoint("llama_cpp_Q4_K_M", "kquant", 200, 9.0),
        ParetoPoint("dominated", "greedy", 150, 15.0),
        ParetoPoint("uniform_rtn_16_16", "floor", 500, 7.0),
    ]
    frontier = pareto_frontier(points)
    assert [point.method for point in frontier] == [
        "uniform_rtn_2_4",
        "between",
        "exact",
        "llama_cpp_Q4_K_M",
        "uniform_rtn_16_16",
    ]
    tied = pareto_frontier(
        [
            ParetoPoint("exact", "exact", 5, 1.0),
            ParetoPoint("greedy", "greedy", 5, 1.0),
        ]
    )
    assert [point.method for point in tied] == ["exact", "greedy"]


def test_dry_run_writes_a_schema_valid_baseline_file(tmp_path: Path) -> None:
    from bitbudget.report import BASELINE_FIELDS, KQUANT_TYPES, UNIFORM_RUNGS, validate_baselines
    from bitbudget.spec import QWEN_0_5B

    output = tmp_path / "baselines.json"
    first = subprocess.run(
        [sys.executable, str(BASELINES_SCRIPT), "--dry-run", "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr
    payload = output.read_bytes()
    second = subprocess.run(
        [sys.executable, str(BASELINES_SCRIPT), "--dry-run", "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert second.returncode == 0, second.stderr
    assert output.read_bytes() == payload

    document = json.loads(payload)
    validate_baselines(document)
    checked = subprocess.run(
        [sys.executable, str(BASELINES_SCRIPT), "--validate", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr

    assert document["dry_run"] is True
    assert document["context_length"] == 512
    assert document["n_parameters"] == 494_032_768
    assert document["model"] == QWEN_0_5B.name
    methods = [f"uniform_rtn_{decoder}_{embedding}" for decoder, embedding in UNIFORM_RUNGS]
    methods.extend(f"llama_cpp_{name}" for name in KQUANT_TYPES)
    assert [row["method"] for row in document["records"]] == methods
    for row in document["records"]:
        assert set(row) == set(BASELINE_FIELDS)
        assert row["wikitext2_ppl"] is None
        assert row["nll"] is None
        assert row["tokens"] is None
        assert row["notes"]
    for decoder_bits, embedding_bits in UNIFORM_RUNGS:
        row = next(
            item
            for item in document["records"]
            if item["method"] == f"uniform_rtn_{decoder_bits}_{embedding_bits}"
        )
        allocation = uniform_allocation(QWEN_0_5B, decoder_bits, embedding_bits)
        assert row["file_nbytes"] == file_nbytes(QWEN_0_5B, allocation)
        assert row["bits_per_param_effective"] == pytest.approx(
            row["file_nbytes"] * 8 / document["n_parameters"]
        )
    for name in KQUANT_TYPES:
        row = next(item for item in document["records"] if item["method"] == f"llama_cpp_{name}")
        assert row["file_nbytes"] is None
        assert row["bits_per_param_effective"] is None

    broken = json.loads(payload)
    del broken["records"][0]["notes"]
    rejected = tmp_path / "broken.json"
    rejected.write_text(json.dumps(broken), encoding="utf-8")
    failed = subprocess.run(
        [sys.executable, str(BASELINES_SCRIPT), "--validate", str(rejected)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert failed.returncode == 1
    from bitbudget.report import validate_baselines as check

    with pytest.raises(ValueError):
        check(broken)


def test_llama_perplexity_log_parses_the_final_estimate() -> None:
    from bitbudget.report import parse_llama_perplexity, scored_tokens_per_chunk

    log = "\n".join(
        [
            "perplexity: calculating perplexity over 114 chunks, n_ctx=512, batch_size=512, n_seq=4",
            "[1]8.2134,[2]7.9872,[114]6.3215,",
            "Final estimate: PPL = 6.3215 +/- 0.04821",
        ]
    )
    parsed = parse_llama_perplexity(log)
    assert parsed["wikitext2_ppl"] == pytest.approx(6.3215)
    assert parsed["tokens"] == 114 * scored_tokens_per_chunk(512)
    assert parsed["nll"] == pytest.approx(math.log(6.3215) * parsed["tokens"])
    with pytest.raises(ValueError):
        parse_llama_perplexity("no estimate here")


def test_on_disk_uniform_file_matches_the_budget_formula(tmp_path: Path) -> None:
    module = _load_baselines()
    allocation = uniform_allocation(TINY, decoder_bits=4, embedding_bits=8)
    path = tmp_path / "nested" / "uniform.mpq"
    size = module.write_serialized_file(path, TINY, allocation)
    assert size == file_nbytes(TINY, allocation)
    assert path.stat().st_size == size
    blob = path.read_bytes()
    assert blob[:4] == MAGIC
    assert blob == build_file(TINY, allocation)


def test_report_builds_frontier_correlations_and_plots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bitbudget import report

    monkeypatch.setattr(report, "plt", None)
    results = tmp_path / "results"
    results.mkdir()
    _write_fixtures(results)
    output = tmp_path / "out"
    summary = report.generate_report(results, output)

    frontier = [point["method"] for point in summary["pareto"]["frontier"]]
    assert frontier == ["uniform_rtn_2_4", "exact", "llama_cpp_Q4_K_M", "uniform_rtn_16_16"]
    assert "greedy" not in frontier
    held_out = summary["additivity"]["held-out"]["predicted_sum_vs_measured_kl"]
    calibration = summary["additivity"]["calibration"]["predicted_sum_vs_measured_kl"]
    assert held_out["pearson"] == pytest.approx(1.0)
    assert held_out["spearman"] == pytest.approx(1.0)
    assert calibration["pearson"] == pytest.approx(-1.0)
    assert calibration["spearman"] == pytest.approx(-1.0)
    assert summary["floor"]["method"] == "uniform_rtn_16_16"
    assert summary["damage"]["largest_unit_damage"]["name"] == "model.layers.0.mlp.gate_proj.weight"
    assert summary["uniform_unspent"] == [
        {"method": "uniform", "budget": 2000, "file_nbytes": 1500, "unspent_bytes": 500}
    ]
    assert summary["ignored"] == ["noise.json"]
    assert "baselines.json" in summary["inputs"]

    markdown = (output / "REPORT.md").read_text(encoding="utf-8")
    for heading in (
        "# Allocation report",
        "## Pareto",
        "## Additivity",
        "## Heatmap",
        "## Unit damage",
        "## Uniform bytes left unspent",
    ):
        assert heading in markdown
    assert "WikiText-2" in markdown
    assert "Pearson" in markdown
    assert "Spearman" in markdown
    assert "model.layers.0.mlp.gate_proj.weight" in markdown
    assert "500" in markdown
    assert "greedy" in markdown
    exact_rows = [line for line in markdown.splitlines() if line.startswith("| exact |")]
    assert any("10.000000" in line and "0.200000" in line for line in exact_rows)
    exact_summary = next(point for point in summary["pareto"]["points"] if point["method"] == "exact")
    assert exact_summary["damage"] == pytest.approx(0.2)
    kquant_summary = next(point for point in summary["pareto"]["points"] if point["series"] == "kquant")
    assert kquant_summary["damage"] == pytest.approx(0.01)
    damage_methods = [point["method"] for point in summary["damage_pareto"]["points"]]
    assert "exact" in damage_methods
    assert "llama_cpp_Q4_K_M" not in damage_methods
    assert all(point["series"] != "kquant" for point in summary["damage_pareto"]["points"])
    assert [point["method"] for point in summary["damage_pareto"]["frontier"]] == ["exact"]
    damage_section = markdown.split("## Damage Pareto", 1)[1].split("## Additivity", 1)[0]
    assert "0.200000" in damage_section
    assert "llama_cpp" not in damage_section

    pareto = (output / "pareto.svg").read_text(encoding="utf-8")
    assert pareto.startswith("<?xml")
    for series in ("exact", "greedy", "uniform", "kquant", "floor"):
        assert f'data-series="{series}"' in pareto
    heatmap = (output / "heatmap.svg").read_text(encoding="utf-8")
    assert 'data-method="exact" data-bits="4"' in heatmap
    assert 'data-method="greedy" data-bits="2"' in heatmap
    assert "Embedding" in heatmap
    assert "q_proj" in heatmap
    additivity = (output / "additivity.svg").read_text(encoding="utf-8")
    assert 'data-split="held-out"' in additivity
    assert 'data-split="calibration"' in additivity

    damage_plot = (output / "damage_pareto.svg").read_text(encoding="utf-8")
    assert damage_plot.startswith("<?xml")
    assert 'data-curve="damage"' in damage_plot
    assert 'data-series="exact"' in damage_plot
    assert 'data-series="kquant"' not in damage_plot
    assert "Damage" in damage_plot

    for name in ("pareto.png", "damage_pareto.png", "heatmap.png", "additivity.png"):
        png = (output / name).read_bytes()
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"IHDR" in png
        width, height = _png_size(png)
        assert width > 0 and height > 0

    again = report.generate_report(results, output)
    assert again == summary
    assert (output / "REPORT.md").read_text(encoding="utf-8") == markdown


def test_unrecognized_json_does_not_stop_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bitbudget import report

    monkeypatch.setattr(report, "plt", None)
    results = tmp_path / "results"
    results.mkdir()
    (results / "unit1_loader_verification.json").write_text(
        json.dumps({"evidence": "live", "reference": {"numel": 1}}),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    summary = report.generate_report(results, output)
    assert summary["inputs"] == []
    assert summary["ignored"] == ["unit1_loader_verification.json"]
    assert summary["pareto"]["frontier"] == []
    text = (output / "REPORT.md").read_text(encoding="utf-8")
    assert "WikiText-2" in text
    assert (output / "pareto.svg").read_text(encoding="utf-8").startswith("<?xml")
    assert (output / "pareto.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_mpl_heatmap_draws_every_panel_and_the_embedding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bitbudget.report import EvalPoint, _mpl_heatmap, heatmap_layout

    exact_bits = _allocation(4, 8)
    greedy_bits = _allocation(2, 4)
    sparse_bits = _allocation(4, 8)
    del sparse_bits["model.layers.0.self_attn.q_proj.weight"]
    points = (
        _eval_point("exact", "exact", exact_bits, budget=1000),
        _eval_point("greedy", "greedy", greedy_bits, budget=1000),
        _eval_point("uniform", "uniform", sparse_bits, budget=2000),
    )
    layout = heatmap_layout(points)
    assert [panel["method"] for panel in layout] == ["exact", "greedy", "uniform"]
    assert layout[0]["matrix"][0][0] == 8
    assert layout[1]["matrix"][0][0] == 4
    assert layout[2]["matrix"][1][0] is None
    assert all(cell != 0 for panel in layout for row in panel["matrix"] for cell in row)

    fake = _RecordingPyplot()
    monkeypatch.setattr("bitbudget.report.plt", fake)
    _mpl_heatmap(tmp_path / "heatmap.png", points)
    drawn = fake.figures[0].axes[0]
    assert len(drawn) == 3
    assert [axis.title for axis in drawn] == ["exact budget 1000", "greedy budget 1000", "uniform budget 2000"]
    assert drawn[0].yticklabels[0] == "Embedding"
    assert drawn[1].yticklabels[0] == "Embedding"
    assert drawn[0].images[0][0][0] == 8.0
    assert drawn[1].images[0][0][0] == 4.0
    assert math.isnan(drawn[2].images[0][1][0])
    assert all(not _is_zero(cell) for axis in drawn for row in axis.images[0] for cell in row)
    assert (tmp_path / "heatmap.png").is_file()


def test_matplotlib_backend_is_agg_when_it_is_installed() -> None:
    from bitbudget import report

    try:
        import matplotlib
    except ImportError:
        assert report.plt is None
        return
    assert report.plt is not None
    assert matplotlib.get_backend().lower() == "agg"


def _png_size(payload: bytes) -> tuple[int, int]:
    assert payload[12:16] == b"IHDR"
    width = int.from_bytes(payload[16:20], "big")
    height = int.from_bytes(payload[20:24], "big")
    return width, height


def _load_baselines():
    spec = importlib.util.spec_from_file_location("run_baselines", BASELINES_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _allocation(decoder_bits: int, embedding_bits: int) -> dict[str, int]:
    bits = {"model.embed_tokens.weight": embedding_bits}
    for layer in (0, 1):
        for projection in PROJECTION_ORDER:
            bits[f"model.layers.{layer}.{projection}.weight"] = decoder_bits
    return bits


def _record(method: str, file_nbytes: int, ppl: float, damage: float | None = None) -> dict[str, object]:
    tokens = 255
    row: dict[str, object] = {
        "method": method,
        "file_nbytes": file_nbytes,
        "bits_per_param_effective": file_nbytes * 8 / 494_032_768,
        "wikitext2_ppl": ppl,
        "nll": math.log(ppl) * tokens,
        "tokens": tokens,
        "notes": "synthetic",
    }
    if damage is not None:
        row["damage"] = damage
    return row


def _eval_point(method: str, series: str, bits: dict[str, int], budget: int) -> "object":
    from bitbudget.report import EvalPoint

    return EvalPoint(
        method,
        series,
        100,
        budget,
        None,
        10.0,
        0.2,
        None,
        tuple(sorted(bits.items())),
        "test",
    )


def _is_zero(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isnan(value) and value == 0


class _RecordingAxes:
    def __init__(self) -> None:
        self.images: list[list[list[float]]] = []
        self.title: str | None = None
        self.yticklabels: list[str] | None = None

    def imshow(self, grid, aspect: str | None = None, vmin: float | None = None, vmax: float | None = None):
        self.images.append(grid)
        return object()

    def set_title(self, title: str) -> None:
        self.title = title

    def set_yticks(self, ticks) -> None:
        return None

    def set_yticklabels(self, labels) -> None:
        self.yticklabels = list(labels)

    def set_xticks(self, ticks) -> None:
        return None

    def set_xticklabels(self, labels, rotation: int = 0) -> None:
        return None

    def set_axis_off(self) -> None:
        return None


class _RecordingFigure:
    def __init__(self, axes) -> None:
        self.axes = axes

    def colorbar(self, image, ax=None) -> None:
        return None

    def tight_layout(self) -> None:
        return None

    def savefig(self, path, format: str | None = None) -> None:
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)


class _RecordingPyplot:
    def __init__(self) -> None:
        self.figures: list[_RecordingFigure] = []

    def subplots(self, nrows: int = 1, ncols: int = 1, figsize=None, dpi: int | None = None, squeeze: bool = True):
        axes = [[_RecordingAxes() for _column in range(ncols)] for _row in range(nrows)]
        figure = _RecordingFigure(axes)
        self.figures.append(figure)
        return figure, axes

    def close(self, figure) -> None:
        return None


def _write_fixtures(results: Path) -> None:
    baselines = {
        "records": [
            _record("uniform_rtn_2_4", 80, 11.0),
            _record("uniform_rtn_16_16", 500, 7.0),
            _record("llama_cpp_Q4_K_M", 200, 9.0, damage=0.01),
        ]
    }
    sweep = {
        "points": [
            {
                "method": "exact",
                "budget": 1000,
                "file_nbytes": 100,
                "wikitext2_ppl": 10.0,
                "damage": 0.2,
                "sum_unit_damage": 0.18,
                "allocation": _allocation(4, 8),
            },
            {
                "method": "greedy",
                "budget": 1000,
                "file_nbytes": 100,
                "wikitext2_ppl": 12.0,
                "damage": 0.4,
                "sum_unit_damage": 0.3,
                "allocation": _allocation(2, 4),
            },
            {
                "method": "uniform",
                "budget": 2000,
                "file_nbytes": 1500,
                "unspent_bytes": 500,
                "wikitext2_ppl": 30.0,
                "damage": 0.9,
                "sum_unit_damage": 0.8,
                "allocation": _allocation(2, 4),
            },
        ]
    }
    additivity = {
        "rows": [
            {"split": "held-out", "predicted_sum": 1.0, "measured_kl": 1.0, "measured_ppl": 10.0},
            {"split": "held-out", "predicted_sum": 2.0, "measured_kl": 2.0, "measured_ppl": 20.0},
            {"split": "held-out", "predicted_sum": 3.0, "measured_kl": 3.0, "measured_ppl": 30.0},
            {"split": "calibration", "predicted_sum": 1.0, "measured_kl": 3.0, "measured_ppl": 30.0},
            {"split": "calibration", "predicted_sum": 2.0, "measured_kl": 2.0, "measured_ppl": 20.0},
            {"split": "calibration", "predicted_sum": 3.0, "measured_kl": 1.0, "measured_ppl": 10.0},
        ]
    }
    damage = {
        "rows": [
            {
                "name": "model.layers.0.mlp.gate_proj.weight",
                "bits": 2,
                "unit_damage": 0.5,
                "layer_output_error": 3.0,
            },
            {"name": "model.layers.1.self_attn.q_proj.weight", "bits": 2, "unit_damage": 0.1},
        ]
    }
    (results / "baselines.json").write_text(json.dumps(baselines), encoding="utf-8")
    (results / "sweep.json").write_text(json.dumps(sweep), encoding="utf-8")
    (results / "additivity.json").write_text(json.dumps(additivity), encoding="utf-8")
    (results / "damage.json").write_text(json.dumps(damage), encoding="utf-8")
    (results / "noise.json").write_text(
        json.dumps({"evidence": "not a measurement", "reference": {"numel": 1}}),
        encoding="utf-8",
    )
