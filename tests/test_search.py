"""Exact CBC search, the toy dynamic program, greedy, and the uniform baseline."""

import json
from pathlib import Path

import numpy as np
import pytest

from bitbudget.search import (
    exact_allocation,
    greedy_allocation,
    toy_dp_allocation,
    uniform_baseline,
)
from bitbudget.serialize import file_nbytes
from bitbudget.spec import QWEN_0_5B, Allocation, ModelSpec, uniform_allocation

TINY = ModelSpec(
    name="tiny",
    n_layers=1,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)
WIDE = ModelSpec(
    name="wide",
    n_layers=2,
    hidden=128,
    intermediate=256,
    vocab=128,
    kv_out=128,
)

Q = "model.layers.0.self_attn.q_proj.weight"
K = "model.layers.0.self_attn.k_proj.weight"
GATE = "model.layers.0.mlp.gate_proj.weight"
_RESULTS = Path(__file__).resolve().parents[1] / "results" / "unit4_search_solver_verification.json"


def _damage(spec: ModelSpec, value: float = 0.0) -> dict[str, dict[int, float]]:
    return {
        unit.name: {bits: value for bits in unit.allowed_bits()}
        for unit in spec.units()
    }


def _with(allocation: Allocation, **updates: int) -> Allocation:
    bits = dict(allocation.bits)
    bits.update(updates)
    return Allocation(bits)


def _minmax(spec: ModelSpec) -> tuple[int, int]:
    smallest = file_nbytes(spec, uniform_allocation(spec, 1, 4))
    largest = file_nbytes(spec, uniform_allocation(spec, 16, 16))
    return smallest, largest


def _random_damage(spec: ModelSpec, seed: int) -> dict[str, dict[int, float]]:
    rng = np.random.default_rng(seed)
    table: dict[str, dict[int, float]] = {}
    for unit in spec.units():
        table[unit.name] = {bits: float(rng.integers(0, 21)) for bits in unit.allowed_bits()}
    return table


def _objective(spec: ModelSpec, allocation: Allocation, damage: dict[str, dict[int, float]]) -> float:
    total = 0.0
    for unit in spec.units():
        total += damage[unit.name][allocation.bit_width(unit)]
    return total


def test_exact_objective_matches_toy_dp_on_every_toy() -> None:
    smallest, largest = _minmax(TINY)
    budgets = [smallest, (smallest + largest) // 2, largest]
    for seed in (0, 1, 2):
        damage = _random_damage(TINY, seed)
        for budget in budgets:
            exact = exact_allocation(TINY, budget, damage)
            toy = toy_dp_allocation(TINY, budget, damage)
            assert exact.objective == toy.objective
            assert dict(exact.allocation.bits) == dict(toy.allocation.bits)
            assert exact.file_bytes == file_nbytes(TINY, exact.allocation)
            assert exact.file_bytes <= budget
            assert exact.unspent_bytes == budget - exact.file_bytes
            assert exact.objective == _objective(TINY, exact.allocation, damage)


def test_smaller_file_cannot_win_by_spending_a_small_positive_kl() -> None:
    damage = _damage(TINY)
    damage[Q] = {1: 1.0, 2: 0.1, 4: 1e-8, 8: 2e-9, 16: 0.0}
    _, budget = _minmax(TINY)
    result = exact_allocation(TINY, budget, damage)
    assert result == toy_dp_allocation(TINY, budget, damage)
    assert result.allocation.bits[Q] == 16
    assert result.objective == 0.0


def test_pruning_retains_toy_optima_and_equal_byte_upgrades_respect_ties() -> None:
    from bitbudget.search import _competitive_widths, _prepare

    low, high = _minmax(TINY)
    for seed in range(4):
        damage = _random_damage(TINY, seed)
        for budget in (low, low + (high - low) // 3, high):
            kept = _competitive_widths(_prepare(TINY, budget, damage))
            expected = toy_dp_allocation(TINY, budget, damage)
            assert set(expected.allocation.bits.items()) <= kept

    large = ModelSpec("large", 6, 128, 256, 128, 128)
    start = uniform_allocation(large, 1, 4)
    damage = _damage(large)
    for name in (Q, K):
        damage[name][1] = 1.0
    budget = file_nbytes(large, _with(start, **{K: 2}))
    assert exact_allocation(large, budget, damage).allocation == _with(start, **{K: 2})
    damage[Q][1] = 2.0
    assert exact_allocation(large, budget, damage).allocation == _with(start, **{Q: 2})


def test_toy_dp_rejects_more_than_eight_units() -> None:
    budget = file_nbytes(WIDE, uniform_allocation(WIDE, 16, 16))
    with pytest.raises(ValueError, match="eight"):
        toy_dp_allocation(WIDE, budget, _damage(WIDE))


def test_greedy_never_beats_the_exact_objective() -> None:
    damage = _damage(TINY)
    damage[Q][8] = 3
    damage[Q][4] = 4
    damage[Q][2] = 100
    damage[Q][1] = 100
    damage[GATE][8] = 10
    for unit in TINY.units():
        if unit.name in (Q, GATE):
            continue
        for bits in unit.allowed_bits():
            if bits != unit.allowed_bits()[-1]:
                damage[unit.name][bits] = 100
    for bits in TINY.units()[0].allowed_bits():
        if bits != 16:
            damage[TINY.units()[0].name][bits] = 100
    damage[GATE][4] = 100
    damage[GATE][2] = 100
    damage[GATE][1] = 100

    budget = file_nbytes(TINY, _with(uniform_allocation(TINY, 16, 16), **{GATE: 8}))
    exact = exact_allocation(TINY, budget, damage)
    greedy = greedy_allocation(TINY, budget, damage)
    assert dict(exact.allocation.bits)[GATE] == 8
    assert all(
        exact.allocation.bit_width(unit) == unit.allowed_bits()[-1]
        for unit in TINY.units()
        if unit.name != GATE
    )
    assert greedy.objective > exact.objective

    smallest, largest = _minmax(TINY)
    for seed in (0, 1, 2):
        table = _random_damage(TINY, seed)
        for budget in (smallest, (smallest + largest) // 2, largest):
            exact = exact_allocation(TINY, budget, table)
            greedy = greedy_allocation(TINY, budget, table)
            assert greedy.objective >= exact.objective
            assert greedy.file_bytes <= budget
            assert greedy.file_bytes == file_nbytes(TINY, greedy.allocation)


def test_exact_objective_never_worsens_as_the_budget_grows() -> None:
    damage = _random_damage(TINY, 4)
    smallest, largest = _minmax(TINY)
    span = largest - smallest
    budgets = [smallest + span * step // 7 for step in range(8)]
    objectives = [exact_allocation(TINY, budget, damage).objective for budget in budgets]
    toy = [toy_dp_allocation(TINY, budget, damage).objective for budget in budgets]
    assert objectives == sorted(objectives, reverse=True)
    assert toy == objectives


def test_solvers_are_deterministic_and_ignore_dict_order() -> None:
    damage = _random_damage(TINY, 5)
    reversed_damage = {name: damage[name] for name in reversed(list(damage))}
    budget = sum(_minmax(TINY)) // 2
    first = exact_allocation(TINY, budget, damage)
    second = exact_allocation(TINY, budget, reversed_damage)
    assert dict(first.allocation.bits) == dict(second.allocation.bits)
    assert first.objective == second.objective
    greedy_first = greedy_allocation(TINY, budget, damage)
    greedy_second = greedy_allocation(TINY, budget, reversed_damage)
    assert dict(greedy_first.allocation.bits) == dict(greedy_second.allocation.bits)


def test_exact_keeps_the_smaller_file_when_unit_damages_tie() -> None:
    damage = _damage(TINY, 50)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][8] = 5
    damage[K][4] = 5
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 8}))
    result = exact_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 4
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 16
    assert result.objective == 5
    assert result.file_bytes < budget


def test_exact_keeps_the_earlier_unit_when_damage_and_size_tie() -> None:
    damage = _damage(TINY, 50)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][8] = 5
    damage[K][8] = 5
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 8}))
    assert file_nbytes(TINY, _with(ceiling, **{Q: 8})) == file_nbytes(TINY, _with(ceiling, **{K: 8}))
    result = exact_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 8
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 16
    toy = toy_dp_allocation(TINY, budget, damage)
    assert dict(result.allocation.bits) == dict(toy.allocation.bits)


def test_exact_prefers_the_smaller_file_when_every_width_ties() -> None:
    damage = _damage(TINY, 1)
    budget = file_nbytes(TINY, uniform_allocation(TINY, 16, 16))
    result = exact_allocation(TINY, budget, damage)
    for unit in TINY.units():
        assert result.allocation.bit_width(unit) == unit.allowed_bits()[0]
    assert result.objective == _objective(TINY, result.allocation, damage)
    assert result.file_bytes == file_nbytes(TINY, uniform_allocation(TINY, 1, 4))


def test_greedy_takes_a_free_step_before_one_that_increases_damage() -> None:
    damage = _damage(TINY, 25)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][8] = 1
    damage[K][8] = 0
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{K: 8}))
    result = greedy_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 8
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 16
    assert result.objective == 0


def test_greedy_breaks_free_steps_toward_the_earlier_unit() -> None:
    damage = _damage(TINY, 25)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 4
    damage[Q][8] = 4
    damage[K][8] = 0
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 8}))
    result = greedy_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 8
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 16


def test_greedy_picks_the_smallest_damage_increase_per_byte() -> None:
    damage = _damage(TINY, 25)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][8] = 9
    damage[K][8] = 2
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 8}))
    result = greedy_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 8
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 16


def test_greedy_breaks_equal_ratios_toward_the_earlier_unit() -> None:
    damage = _damage(TINY, 25)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][8] = 4
    damage[K][8] = 4
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 8}))
    result = greedy_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 8
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == K)) == 16


def test_greedy_stops_when_the_maximum_file_already_fits() -> None:
    damage = _damage(TINY, 0)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 5
    budget = file_nbytes(TINY, uniform_allocation(TINY, 16, 16))
    greedy = greedy_allocation(TINY, budget, damage)
    exact = exact_allocation(TINY, budget, damage)
    for unit in TINY.units():
        assert greedy.allocation.bit_width(unit) == unit.allowed_bits()[-1]
    assert greedy.objective == 5 * len(TINY.units())
    assert exact.objective < greedy.objective
    assert greedy.unspent_bytes == 0


def test_uniform_leaves_bytes_unspent_when_the_next_shared_width_does_not_fit() -> None:
    low = file_nbytes(TINY, uniform_allocation(TINY, 2, 4))
    high = file_nbytes(TINY, uniform_allocation(TINY, 4, 4))
    budget = high - 1
    result = uniform_baseline(TINY, budget)
    assert result.decoder_bits == 2
    assert result.embedding_bits == 4
    assert result.file_bytes == low
    assert result.unspent_bytes == budget - low
    assert result.unspent_bytes > 0
    decoder_bits = {
        unit.name: result.allocation.bit_width(unit)
        for unit in TINY.units()
        if unit.kind == "decoder"
    }
    assert set(decoder_bits.values()) == {2}


def test_uniform_does_not_spend_leftover_on_the_embedding() -> None:
    four = file_nbytes(TINY, uniform_allocation(TINY, 4, 4))
    raised = file_nbytes(TINY, uniform_allocation(TINY, 4, 8))
    eight = file_nbytes(TINY, uniform_allocation(TINY, 8, 8))
    assert four < raised < eight
    result = uniform_baseline(TINY, raised)
    assert result.decoder_bits == 4
    assert result.embedding_bits == 4
    assert result.file_bytes == four
    assert result.unspent_bytes == raised - four


def test_uniform_spends_the_budget_exactly_on_its_own_rung() -> None:
    allocation = uniform_allocation(QWEN_0_5B, 8, 8)
    budget = file_nbytes(QWEN_0_5B, allocation)
    result = uniform_baseline(QWEN_0_5B, budget)
    assert result.decoder_bits == 8
    assert result.embedding_bits == 8
    assert result.file_bytes == budget
    assert result.unspent_bytes == 0
    ends = uniform_baseline(QWEN_0_5B, file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 2, 4)))
    assert (ends.decoder_bits, ends.embedding_bits) == (2, 4)
    assert ends.unspent_bytes == 0


def test_one_bit_stays_available_to_the_search() -> None:
    damage = _damage(TINY, 10)
    for unit in TINY.units():
        damage[unit.name][unit.allowed_bits()[-1]] = 0
    damage[Q][1] = 0
    ceiling = uniform_allocation(TINY, 16, 16)
    budget = file_nbytes(TINY, _with(ceiling, **{Q: 1}))
    result = exact_allocation(TINY, budget, damage)
    assert result.allocation.bit_width(next(unit for unit in TINY.units() if unit.name == Q)) == 1
    assert result.objective == 0
    toy = toy_dp_allocation(TINY, budget, damage)
    assert dict(result.allocation.bits) == dict(toy.allocation.bits)


def test_an_infeasible_budget_is_rejected() -> None:
    budget = file_nbytes(TINY, uniform_allocation(TINY, 1, 4)) - 1
    damage = _damage(TINY)
    with pytest.raises(ValueError, match="Budget"):
        exact_allocation(TINY, budget, damage)
    with pytest.raises(ValueError, match="Budget"):
        greedy_allocation(TINY, budget, damage)
    with pytest.raises(ValueError, match="Budget"):
        toy_dp_allocation(TINY, budget, damage)
    with pytest.raises(ValueError, match="Budget"):
        uniform_baseline(TINY, budget)


def test_budget_must_be_a_whole_number_of_bytes() -> None:
    damage = _damage(TINY)
    budget = file_nbytes(TINY, uniform_allocation(TINY, 16, 16))
    with pytest.raises(TypeError):
        exact_allocation(TINY, budget + 0.5, damage)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        greedy_allocation(TINY, True, damage)  # type: ignore[arg-type]


def test_damage_must_cover_every_unit_and_be_finite() -> None:
    damage = _damage(TINY)
    budget = file_nbytes(TINY, uniform_allocation(TINY, 16, 16))
    incomplete = dict(damage)
    del incomplete[Q]
    with pytest.raises(ValueError, match=Q):
        exact_allocation(TINY, budget, incomplete)
    missing_width = _damage(TINY)
    del missing_width[Q][1]
    with pytest.raises(ValueError, match="1"):
        greedy_allocation(TINY, budget, missing_width)
    missing_width[Q][1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        toy_dp_allocation(TINY, budget, missing_width)


def test_exact_and_greedy_run_past_the_toy_limit_and_on_the_full_model() -> None:
    # Three layers is 22 Units, past the toy dynamic program, and still small
    # enough that CBC's tie-break finishes with the symmetric scores below.
    wide = ModelSpec(
        name="wide-search",
        n_layers=3,
        hidden=128,
        intermediate=256,
        vocab=128,
        kv_out=128,
    )
    damage = {
        unit.name: {bits: float(unit.allowed_bits()[-1] - bits) for bits in unit.allowed_bits()}
        for unit in wide.units()
    }
    smallest, largest = _minmax(wide)
    budget = (smallest + largest) // 2
    exact = exact_allocation(wide, budget, damage)
    again = exact_allocation(wide, budget, damage)
    greedy = greedy_allocation(wide, budget, damage)
    assert dict(exact.allocation.bits) == dict(again.allocation.bits)
    assert exact.file_bytes <= budget
    assert exact.file_bytes == file_nbytes(wide, exact.allocation)
    assert greedy.objective >= exact.objective
    assert greedy.file_bytes <= budget
    wider = exact_allocation(wide, budget + 5_000, damage)
    assert wider.objective <= exact.objective

    full_damage = {
        unit.name: {bits: float(unit.allowed_bits()[-1] - bits) for bits in unit.allowed_bits()}
        for unit in QWEN_0_5B.units()
    }
    full_budget = file_nbytes(QWEN_0_5B, uniform_allocation(QWEN_0_5B, 8, 8))
    full_greedy = greedy_allocation(QWEN_0_5B, full_budget, full_damage)
    full_again = greedy_allocation(QWEN_0_5B, full_budget, full_damage)
    assert dict(full_greedy.allocation.bits) == dict(full_again.allocation.bits)
    assert full_greedy.file_bytes <= full_budget
    assert full_greedy.file_bytes == file_nbytes(QWEN_0_5B, full_greedy.allocation)
    assert full_greedy.objective >= 0


def _verification_payload() -> dict[str, object]:
    damage = _random_damage(TINY, 7)
    smallest, largest = _minmax(TINY)
    budgets = [smallest, (smallest + largest) // 2, largest]
    cases = []
    for budget in budgets:
        exact = exact_allocation(TINY, budget, damage)
        toy = toy_dp_allocation(TINY, budget, damage)
        greedy = greedy_allocation(TINY, budget, damage)
        cases.append(
            {
                "budget": budget,
                "ilp_objective": exact.objective,
                "dp_objective": toy.objective,
                "greedy_objective": greedy.objective,
                "ilp_file_bytes": exact.file_bytes,
                "allocations_match": dict(exact.allocation.bits) == dict(toy.allocation.bits),
                "greedy_gap": greedy.objective - exact.objective,
            }
        )
    return {
        "unit": 4,
        "solver": "CBC",
        "cases": cases,
        "ilp_matches_dp": all(case["allocations_match"] for case in cases),
        "greedy_never_beats_ilp": all(case["greedy_gap"] >= 0 for case in cases),
        "monotonic": cases[0]["ilp_objective"] >= cases[1]["ilp_objective"] >= cases[2]["ilp_objective"],
    }


def test_committed_verification_matches_a_fresh_solve() -> None:
    fresh = _verification_payload()
    committed = json.loads(_RESULTS.read_text())
    assert committed == fresh
