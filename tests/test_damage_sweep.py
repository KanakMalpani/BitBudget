"""Per-unit KL damage, the additivity check, and the budget sweep.

The model is a tiny causal LM on CPU. Nothing here downloads the released
checkpoint.
"""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from bitbudget.damage import (
    correlation_summary,
    inference_dtype,
    layer_output_proxy,
    mean_token_kl,
    measure_damage_tables,
    round_to_nearest_weight,
    run_additivity,
    score_allocation,
)
from bitbudget.report import generate_report, load_results, sweep_budgets
from bitbudget.quantize import dequantize_weight, quantize_weight
from bitbudget.serialize import file_nbytes
from bitbudget.spec import QWEN_0_5B, Allocation, ModelSpec, Unit, uniform_allocation
from bitbudget.sweep import run_sweep, spec_budgets

TINY = ModelSpec(
    name="tiny",
    n_layers=1,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)

QWEN_BUDGETS = [
    173_179_536,
    210_561_458,
    247_943_380,
    285_325_302,
    322_707_224,
    360_089_145,
    397_471_067,
    434_852_989,
    472_234_911,
    509_616_833,
]
QWEN_FP16_FLOOR = 988_099_859


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = hidden_states.float() * torch.rsqrt(variance + 1e-5)
        return normalized * self.weight


class _Attention(nn.Module):
    def __init__(self, hidden: int, kv_out: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=True)
        self.k_proj = nn.Linear(hidden, kv_out, bias=True)
        self.v_proj = nn.Linear(hidden, kv_out, bias=True)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)
        return self.o_proj(query + key + value)


class _MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = nn.functional.silu(self.gate_proj(hidden_states))
        return self.down_proj(gate * self.up_proj(hidden_states))


class _Block(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.self_attn = _Attention(spec.hidden, spec.kv_out)
        self.mlp = _MLP(spec.hidden, spec.intermediate)
        self.input_layernorm = _RMSNorm(spec.hidden)
        self.post_attention_layernorm = _RMSNorm(spec.hidden)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class _Body(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(spec.vocab, spec.hidden)
        self.layers = nn.ModuleList([_Block(spec) for _ in range(spec.n_layers)])
        self.norm = _RMSNorm(spec.hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return self.norm(hidden_states)


class TinyCausalLM(nn.Module):
    """One decoder block whose parameter names match `ModelSpec.units`."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.model = _Body(spec)
        self.lm_head = nn.Linear(spec.hidden, spec.vocab, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))


def _model() -> TinyCausalLM:
    torch.manual_seed(0)
    model = TinyCausalLM(TINY)
    model.eval()
    # The fp16 floor is the Reference when every weight already lies on the
    # fp16 grid. Snap the matrices through the same round-to-nearest the file uses.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            if parameter.ndim != 2:
                continue
            matrix = parameter.detach().float().cpu().numpy()
            restored = dequantize_weight(matrix.shape, quantize_weight(matrix, 16))
            parameter.copy_(torch.from_numpy(restored))
    return model


def _ids() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, TINY.vocab, (2, 8), generator=generator)


def _pearson(left: list[float], right: list[float]) -> float:
    count = len(left)
    mean_left = sum(left) / count
    mean_right = sum(right) / count
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right, strict=True))
    left_sq = sum((a - mean_left) ** 2 for a in left)
    right_sq = sum((b - mean_right) ** 2 for b in right)
    return numerator / math.sqrt(left_sq * right_sq)


def _ranks(values: list[float]) -> list[float]:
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


def test_sixteen_bit_self_kl_is_zero_and_quantized_kl_is_nonnegative() -> None:
    logits = torch.randn(2, 4, 16)
    shifted = logits.clone()
    shifted[..., 0] += 1
    assert mean_token_kl(logits, logits) == 0.0
    assert mean_token_kl(logits, shifted) > 0.0

    tables = measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert tables["complete"] is True
    assert len(tables["units"]) == len(TINY.units())
    saw_quantized = False
    for unit, row in zip(TINY.units(), tables["units"], strict=True):
        assert row["name"] == unit.name
        widths = {int(entry["bits"]): entry for entry in row["widths"]}
        assert set(widths) == set(unit.allowed_bits())
        assert widths[16]["kl"] == 0.0
        for bits, entry in widths.items():
            assert entry["kl"] >= 0.0
            if bits != 16 and entry["kl"] > 0.0:
                saw_quantized = True
    assert saw_quantized


def test_checkpoint_resume_writes_bit_exact_tables(tmp_path: Path) -> None:
    partial = tmp_path / "partial" / "tables.json"
    finished = tmp_path / "full" / "tables.json"
    resumed = measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
        checkpoint_path=partial,
        checkpoint_every=1,
        stop_after=2,
    )
    assert resumed["complete"] is False
    assert [row["name"] for row in resumed["units"]] == [unit.name for unit in TINY.units()[:2]]

    measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
        checkpoint_path=partial,
        checkpoint_every=1,
    )
    measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
        checkpoint_path=finished,
        checkpoint_every=1,
    )
    assert partial.read_bytes() == finished.read_bytes()
    document = json.loads(partial.read_text(encoding="utf-8"))
    assert document["complete"] is True
    assert len(document["units"]) == len(TINY.units())
    with pytest.raises(ValueError, match="calibration"):
        measure_damage_tables(_model(), TINY, _ids().flip(0), checkpoint_path=partial, device=torch.device("cpu"))


def test_fp16_is_measured_when_the_cast_changes_the_reference() -> None:
    model = _model()
    weight = model.model.embed_tokens.weight
    weight.mul_(0.025)
    original = weight.clone()
    reference = model(_ids())
    weight.copy_(original.half().float())
    expected = mean_token_kl(reference, model(_ids()))
    weight.copy_(original)
    assert expected > 0
    tables = measure_damage_tables(model, TINY, _ids(), stop_after=1, device=torch.device("cpu"))
    fp16 = tables["units"][0]["widths"][-1]
    assert fp16["bits"] == 16
    assert fp16["kl"] == pytest.approx(expected)
    assert torch.equal(weight, original)


def test_held_out_damage_and_perplexity_use_the_baseline_window() -> None:
    model = _model()
    ids = _ids()
    reference = model(ids)
    allocation = uniform_allocation(TINY, 2, 4)
    _, ppl, damage = score_allocation(
        model, TINY, allocation, ids, ids.flatten(), batch_size=2, context_length=8,
        device=torch.device("cpu"), compute_dtype=torch.float32,
    )
    assert torch.equal(model(ids), reference)
    for unit in TINY.units():
        weight = model.get_parameter(unit.name)
        weight.copy_(torch.from_numpy(round_to_nearest_weight(unit, weight.numpy(), allocation.bit_width(unit))))
    logits = model(ids)[:, 4:7]
    assert damage == pytest.approx(mean_token_kl(reference[:, 4:7], logits))
    nll = nn.functional.cross_entropy(logits.reshape(-1, TINY.vocab), ids[:, 5:].reshape(-1), reduction="sum")
    assert math.log(ppl) == pytest.approx(float(nll) / 6)


def test_layer_output_proxy_matches_direct_forward_mse() -> None:
    torch.manual_seed(2)
    layer = nn.Linear(128, 32, bias=True)
    inputs = torch.randn(2, 5, 128)
    with torch.inference_mode():
        reference = layer(inputs)
        unit = Unit("probe.weight", "decoder", 32, 128)
        quantized = torch.from_numpy(
            round_to_nearest_weight(unit, layer.weight.detach().float().cpu().numpy(), 4)
        )
        copied = nn.Linear(128, 32, bias=True)
        copied.load_state_dict(layer.state_dict())
        copied.weight.copy_(quantized)
        direct = copied(inputs)
    proxy = layer_output_proxy(reference, direct)
    gap = (reference - direct).float()
    assert proxy.mse == float((gap * gap).mean())
    assert proxy.squared_error == float((gap * gap).sum())
    assert proxy.cosine == float(
        torch.nn.functional.cosine_similarity(reference.float().reshape(1, -1), direct.float().reshape(1, -1))
    )


def test_correlation_summary_matches_hand_computed_pearson_and_spearman() -> None:
    predicted = [1.0, 2.0, 3.0, 4.0]
    measured = [1.0, 2.0, 3.0, 5.0]
    summary = correlation_summary(predicted, measured)
    assert summary["pearson_r"] == 6.5 / math.sqrt(43.75)
    assert summary["spearman_rho"] == 1.0
    assert summary["mae"] == 0.25
    assert summary["r2"] == 1.0 - (1.0 / 8.75)
    assert summary["n"] == 4

    tied = [1.0, 2.0, 2.0, 4.0]
    other = [1.0, 2.0, 3.0, 4.0]
    ranked = correlation_summary(tied, other)
    assert ranked["spearman_rho"] == _pearson(_ranks(tied), _ranks(other))
    assert ranked["pearson_r"] == _pearson(tied, other)


def test_additivity_runner_writes_exact_correlations(tmp_path: Path) -> None:
    tables = measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
    )
    budgets, _floor = spec_budgets(TINY)
    destination = tmp_path / "additivity.json"
    document = run_additivity(
        _model(),
        TINY,
        tables,
        _ids(),
        budgets=budgets,
        n=8,
        seed=0,
        batch_size=2,
        device=torch.device("cpu"),
        output_path=destination,
    )
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written == document
    assert written["seed"] == 0
    assert written["n"] == 8
    assert len(written["rows"]) == 8
    predicted = [float(row["predicted_kl"]) for row in written["rows"]]
    measured = [float(row["measured_kl"]) for row in written["rows"]]
    summary = written["summary"]
    assert summary["pearson_r"] == _pearson(predicted, measured)
    assert summary["spearman_rho"] == _pearson(_ranks(predicted), _ranks(measured))
    assert summary["mae"] == sum(abs(a - b) for a, b in zip(predicted, measured, strict=True)) / 8
    mean_measured = sum(measured) / 8
    residual = sum((a - b) ** 2 for a, b in zip(measured, predicted, strict=True))
    total = sum((value - mean_measured) ** 2 for value in measured)
    assert summary["r2"] == 1.0 - residual / total
    for row in written["rows"]:
        assert row["perplexity"] is None
        bits = {entry["name"]: int(entry["bits"]) for entry in row["bits"]}
        allocation = Allocation(bits)
        assert row["file_bytes"] == file_nbytes(TINY, allocation)
        assert row["budget"] in budgets
        assert file_nbytes(TINY, allocation) <= row["budget"]


def test_inference_dtype_is_fp16_on_t4_and_p100() -> None:
    assert inference_dtype(torch.device("cpu")) == torch.float32
    assert inference_dtype(torch.device("cuda"), capability=(7, 5)) == torch.float16
    assert inference_dtype(torch.device("cuda"), capability=(6, 0)) == torch.float16
    assert inference_dtype(torch.device("cuda"), capability=(8, 0)) == torch.bfloat16
    assert inference_dtype(torch.device("cuda"), capability=(5, 2)) == torch.float32


def test_qwen_sweep_is_ten_budgets_plus_the_fp16_floor() -> None:
    budgets, floor = spec_budgets(QWEN_0_5B)
    assert list(sweep_budgets()) == budgets
    assert budgets == QWEN_BUDGETS
    assert floor == QWEN_FP16_FLOOR
    assert budgets[0] == file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 2, 4))
    assert budgets[-1] == file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 8, 8))
    assert floor == file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 16, 16))
    assert budgets == sorted(set(budgets))


def test_sweep_runner_writes_valid_sweep_json(tmp_path: Path) -> None:
    tables = measure_damage_tables(
        _model(),
        TINY,
        _ids(),
        batch_size=2,
        device=torch.device("cpu"),
    )
    budgets, floor = spec_budgets(TINY)
    held_out = torch.arange(32, dtype=torch.long) % TINY.vocab
    destination = tmp_path / "sweep.json"
    file_dir = tmp_path / "files"
    document = run_sweep(
        _model(),
        TINY,
        tables,
        _ids(),
        held_out,
        output_path=destination,
        file_dir=file_dir,
        batch_size=2,
        context_length=8,
        device=torch.device("cpu"),
    )
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written == document
    assert written["complete"] is True
    assert written["budgets"] == budgets
    assert written["fp16_floor_bytes"] == floor
    assert len(written["points"]) == 11
    assert [point["kind"] for point in written["points"][:10]] == ["sweep"] * 10
    assert [point["budget"] for point in written["points"][:10]] == budgets
    floor_point = written["points"][10]
    assert floor_point["kind"] == "fp16_floor"
    assert floor_point["budget"] == floor
    for point in written["points"]:
        uniform = point["uniform"]
        assert uniform is not None
        bits = {entry["name"]: int(entry["bits"]) for entry in uniform["bits"]}
        allocation = Allocation(bits)
        assert uniform["file_bytes"] == file_nbytes(TINY, allocation)
        assert uniform["st_size"] == uniform["file_bytes"]
        path = Path(uniform["path"])
        assert path.is_file()
        assert path.stat().st_size == uniform["file_bytes"]
        assert uniform["calibration_kl"] >= 0.0
        assert uniform["perplexity"] > 0.0
        assert math.isfinite(uniform["held_out_kl"])
        assert uniform["held_out_kl"] >= 0.0
        assert uniform["damage"] == uniform["held_out_kl"]
        if point["kind"] == "fp16_floor":
            assert set(bits.values()) == {16}
            assert uniform["held_out_kl"] == 0.0
            assert uniform["damage"] == 0.0
            assert point["exact"] is point["greedy"] is None

    # Feed the actual output of all three runners to the reporting layer.
    (tmp_path / "tables.json").write_text(json.dumps(tables), encoding="utf-8")
    draws = run_additivity(
        _model(), TINY, tables, _ids(), budgets=budgets, n=4, held_out_ids=held_out,
        perplexity_ids=held_out, context_length=8, device=torch.device("cpu"),
        output_path=tmp_path / "additivity.json",
    )
    study = load_results(tmp_path)
    assert not study.ignored
    assert len(study.damage) == 38
    assert study.damage[0].layer_output_error == tables["units"][0]["widths"][0]["squared_error"]
    assert len(study.points) == 31
    assert len(study.additivity) == 8
    assert all((row.measured_ppl is None) == (row.split == "calibration") for row in study.additivity)
    report = generate_report(tmp_path, tmp_path / "report")
    assert report["heatmap"]["budgets"] == budgets
    assert report["heatmap"]["methods"] == ["exact", "greedy", "uniform"]
    assert len(report["uniform_unspent"]) == len(report["greedy_gap"]) == 10
    assert report["floor"]["damage"] == 0
    for split, key in (("calibration", "summary"), ("held-out", "held_out_summary")):
        group = report["additivity"][split]
        assert group["n"] == 4
        assert group["predicted_sum_vs_measured_kl"]["spearman"] == pytest.approx(draws[key]["spearman_rho"])

    damaged = Path(document["points"][0]["exact"]["path"])
    damaged.write_bytes(b"short")
    kwargs = dict(output_path=destination, file_dir=file_dir, batch_size=2, context_length=8, device=torch.device("cpu"))
    resumed = run_sweep(_model(), TINY, tables, _ids(), held_out, **kwargs)
    assert resumed == document
    assert damaged.stat().st_size == document["points"][0]["exact"]["file_bytes"]
    with pytest.raises(ValueError, match="inputs"):
        run_sweep(_model(), TINY, tables, _ids(), held_out.flip(0), **kwargs)
