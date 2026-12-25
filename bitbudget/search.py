"""Search for an Allocation whose serialized file fits a Budget.

The exact search minimizes the sum of Unit damages with CBC through PuLP.
Two Allocations with the same sum keep the smaller file, then the earlier
assignment in ``spec.units()`` order: at the first Unit where they differ, the
bit-width that comes first in that Unit's ``allowed_bits()`` wins. Greedy
starts at every Unit's maximum bit-width and lowers one Unit by one rung at a
time until the file fits. A step that does not increase Unit damage is taken
before any step that does; otherwise the step with the smallest increase in
Unit damage per byte saved is taken. A uniform Allocation gives every decoder
Unit one shared width and leaves leftover bytes unspent.
"""

import functools
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import pulp

from bitbudget.serialize import file_nbytes
from bitbudget.spec import Allocation, ModelSpec, Unit, uniform_allocation

# Five allowed decoder widths, so a step of one rank on an earlier Unit
# outweighs every later rank in the chunk. Six Units keep the largest
# coefficient well inside the range where a difference of one rank is exact.
_LEX_BASE = 5
_LEX_CHUNK = 6
_UNIFORM_RUNGS = (
    (1, 4),
    (2, 4),
    (4, 4),
    (8, 8),
    (16, 16),
)


@dataclass(frozen=True)
class SolvedAllocation:
    """An Allocation chosen by a search, with the sum it was scored on."""

    allocation: Allocation
    objective: float
    file_bytes: int
    unspent_bytes: int


@dataclass(frozen=True)
class UniformBaseline:
    """One shared decoder width. ``unspent_bytes`` is the Budget it does not use."""

    allocation: Allocation
    decoder_bits: int
    embedding_bits: int
    file_bytes: int
    unspent_bytes: int


@dataclass(frozen=True)
class _Problem:
    spec: ModelSpec
    budget: int
    damage: dict[str, dict[int, float]]
    base: int
    extra: dict[str, dict[int, int]]

    @property
    def limit(self) -> int:
        return self.budget - self.base


def _competitive_widths(problem: _Problem) -> set[tuple[str, int]]:
    """Remove only choices proved worse than a feasible incumbent.

    Fix the large tied Embedding in turn. For any nonnegative byte price p,
    sum(min(damage + p * bytes)) - p * limit is a lower bound. Forcing a
    width increases this bound by its excess over its own row minimum.
    CBC still solves all surviving choices, including every possible tie.
    """
    embedding, *rest = problem.spec.units()
    units = [u.name for u in rest]
    extra, damage = problem.extra, problem.damage
    best = math.inf
    bounds = []
    for bit in embedding.allowed_bits():
        limit = problem.limit - extra[embedding.name][bit]
        if limit < 0:
            continue
        base = damage[embedding.name][bit]
        low, high = 0.0, 1.0
        # Find the price at which the cheapest penalized assignment fits.
        for _ in range(72):
            price = (low + high) / 2
            picks = {
                u: min(damage[u], key=lambda b: damage[u][b] + price * extra[u][b])
                for u in units
            }
            used = sum(extra[u][b] for u, b in picks.items())
            if used > limit:
                low = price
            else:
                high = price
        price = high
        picks = {
            u: min(damage[u], key=lambda b: damage[u][b] + price * extra[u][b])
            for u in units
        }
        slack = limit - sum(extra[u][b] for u, b in picks.items())
        objective = base + math.fsum(damage[u][b] for u, b in picks.items())
        bound = objective - price * slack
        changes = []
        for u, selected in picks.items():
            for b in damage[u]:
                size = extra[u][b] - extra[u][selected]
                delta = damage[u][b] - damage[u][selected]
                changes.append((delta + price * size, u, b, size, delta))
        bounds.append((bit, bound, changes))
        if slack >= 0:
            best = min(best, objective)
        # A few nearby feasible assignments strengthen the upper bound.
        # The neighborhood limits affect speed only, never feasibility.
        moves = sorted(row for row in changes if row[2] != picks[row[1]])[:64]
        for n in (1, 2, 3):
            for group in itertools.combinations(moves, n):
                if sum(row[3] for row in group) > slack or len({row[1] for row in group}) != n:
                    continue
                best = min(best, objective + sum(row[4] for row in group))
    margin = 1e-10 * max(1.0, abs(best))
    keep = set()
    for bit, bound, changes in bounds:
        if bound <= best + margin:
            keep.add((embedding.name, bit))
            keep.update((u, b) for cost, u, b, _, _ in changes if bound + cost <= best + margin)
    return keep


def _order_equal_increments(model, problem, units, choice, competitive):
    """If two upgrades cost the same bytes, prefer the larger damage saving.

    A solution selecting the worse upgrade and leaving the better one at
    its lower rung can exchange them without affecting its size. For equal
    savings, upgrade the later Unit to leave the earlier one smaller.
    """
    upgrades = {}
    for index, unit in enumerate(units):
        name = unit.name
        widths = [b for b in unit.allowed_bits() if (name, b) in competitive]
        for low, high in itertools.combinations(widths, 2):
            size = problem.extra[name][high] - problem.extra[name][low]
            saving = problem.damage[name][low] - problem.damage[name][high]
            upgrades.setdefault(size, []).append((saving, index, name, low, high))
    for group in upgrades.values():
        # These cuts are optional. Avoid quadratic expansion on flat tables.
        if len(group) > 48:
            continue
        for first, second in itertools.combinations(sorted(group), 2):
            _, _, left, _, high = first
            _, _, right, low, _ = second
            if left != right:
                model += choice[left, high] + choice[right, low] <= 1


def exact_allocation(
    spec: ModelSpec,
    budget: int,
    damage: Mapping[str, Mapping[int, float]],
) -> SolvedAllocation:
    """Feasible Allocation with the smallest sum of Unit damages.

    CBC solves the integer program. Ties keep the smaller file, then the
    earlier assignment in ``spec.units()`` order.
    """
    problem = _prepare(spec, budget, damage)
    units = problem.spec.units()
    solver = _cbc()
    model = pulp.LpProblem("exact_allocation", pulp.LpMinimize)
    choice: dict[tuple[str, int], pulp.LpVariable] = {}
    for index, unit in enumerate(units):
        for bits in unit.allowed_bits():
            choice[unit.name, bits] = model.add_variable(
                f"u{index}b{bits}",
                cat=pulp.LpBinary,
            )
        model += (
            pulp.lpSum(choice[unit.name, bits] for bits in unit.allowed_bits()) == 1,
            f"one_{index}",
        )
    # Unit KL differences can be much smaller than CBC's absolute tolerances.
    # Subtract the unavoidable part of each row and scale the whole objective
    # together, preserving the relative cost of changes across Units.
    minima = {name: min(row.values()) for name, row in problem.damage.items()}
    span = max(max(row.values()) - minima[name] for name, row in problem.damage.items())
    scale = 100_000 / span if span else 1.0
    damage_expr = pulp.lpSum(
        (problem.damage[unit.name][bits] - minima[unit.name]) * scale * choice[unit.name, bits]
        for unit in units
        for bits in unit.allowed_bits()
    )
    size_expr = pulp.lpSum(
        problem.extra[unit.name][bits] * choice[unit.name, bits]
        for unit in units
        for bits in unit.allowed_bits()
    )
    model += size_expr <= problem.limit, "budget"
    if len(units) >= 40:
        competitive = _competitive_widths(problem)
        for key, var in choice.items():
            if key not in competitive:
                model += var == 0
        _order_equal_increments(model, problem, units, choice, competitive)
    model.setObjective(damage_expr)
    _require_optimal(model.solve(solver), integer_objective=False)
    _snap_choice(units, choice)
    # Later solves reuse this integer point. Finding any other feasible
    # Allocation at the winning damage and file size is a tight knapsack.
    solver.optionsDict["warmStart"] = True

    chosen = _read_bits(units, choice)
    best_damage = _sum_damage(problem, chosen)
    # Center the constraint at the winning assignment. Its contribution is
    # exactly zero, so the byte tie-break needs no fixed allowance in KL.
    model += pulp.lpSum(
        (problem.damage[u.name][b] - problem.damage[u.name][chosen[u.name]]) * scale * choice[u.name, b]
        for u in units for b in u.allowed_bits()
    ) <= 0, "damage_tie"
    model.setObjective(size_expr)
    _require_optimal(model.solve(solver))
    _snap_choice(units, choice)

    chosen = _read_bits(units, choice)
    best_excess = _sum_extra(problem, chosen)
    model += size_expr <= best_excess, "size_tie"
    _assign_bits(units, choice, _sorted_identical(problem, units, chosen))
    _order_identical_units(model, problem, units, choice)
    for start in range(0, len(units), _LEX_CHUNK):
        chunk = units[start : start + _LEX_CHUNK]
        model.setObjective(_lex_objective(chunk, choice))
        _require_optimal(model.solve(solver))
        _snap_choice(units, choice)
        for offset, unit in enumerate(chunk):
            picked = _one_width(unit, choice)
            model += choice[unit.name, picked] == 1, f"fix_{start + offset}"
    chosen = _read_bits(units, choice)
    if _sum_damage(problem, chosen) > best_damage and not math.isclose(
        _sum_damage(problem, chosen), best_damage, rel_tol=1e-12
    ):
        raise RuntimeError("CBC tie-break increased the minimum Unit damage")
    allocation = Allocation({unit.name: chosen[unit.name] for unit in units})
    return _finish(problem, allocation)


def toy_dp_allocation(
    spec: ModelSpec,
    budget: int,
    damage: Mapping[str, Mapping[int, float]],
) -> SolvedAllocation:
    """Dynamic program over byte steps. It checks the exact search on at most eight Units."""
    units = spec.units()
    if len(units) > 8:
        raise ValueError("the toy dynamic program checks at most eight Units")
    problem = _prepare(spec, budget, damage)
    # excess bytes -> (sum of Unit damages, bit-widths in spec.units() order)
    reachable: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for unit in units:
        updated: dict[int, tuple[float, tuple[int, ...]]] = {}
        row_extra = problem.extra[unit.name]
        row_damage = problem.damage[unit.name]
        for size, (objective, chosen) in reachable.items():
            for bits in unit.allowed_bits():
                new_size = size + row_extra[bits]
                if new_size > problem.limit:
                    continue
                candidate = (objective + row_damage[bits], chosen + (bits,))
                previous = updated.get(new_size)
                if previous is None or candidate < previous:
                    updated[new_size] = candidate
        reachable = updated
    if not reachable:
        raise ValueError("no Allocation fits the Budget")
    chosen_bits = min(
        reachable.items(),
        key=lambda item: (item[1][0], item[0], item[1][1]),
    )[1][1]
    allocation = Allocation(
        {unit.name: bits for unit, bits in zip(units, chosen_bits, strict=True)}
    )
    return _finish(problem, allocation)


def greedy_allocation(
    spec: ModelSpec,
    budget: int,
    damage: Mapping[str, Mapping[int, float]],
) -> SolvedAllocation:
    """Lower one Unit at a time from its maximum bit-width until the file fits.

    A step whose Unit damage does not increase is taken first. The earlier
    Unit in ``spec.units()`` breaks ties inside that group. Any other step is
    the one with the smallest increase in Unit damage per byte saved, and the
    earlier Unit breaks an equal ratio.
    """
    problem = _prepare(spec, budget, damage)
    units = problem.spec.units()
    chosen = {unit.name: unit.allowed_bits()[-1] for unit in units}
    max_steps = sum(len(unit.allowed_bits()) - 1 for unit in units)
    for _step in range(max_steps + 1):
        if _sum_extra(problem, chosen) <= problem.limit:
            allocation = Allocation({unit.name: chosen[unit.name] for unit in units})
            return _finish(problem, allocation)
        move = _greedy_step(units, chosen, problem)
        if move is None:
            break
        name, lower = move
        chosen[name] = lower
    raise ValueError("no Allocation fits the Budget")


def uniform_baseline(spec: ModelSpec, budget: int) -> UniformBaseline:
    """Highest shared decoder width that fits, with leftover bytes left unspent.

    The rungs are decoder/embedding widths (1, 4), (2, 4), (4, 4), (8, 8),
    and (16, 16). A Budget that falls short of the next rung does not raise
    the Embedding on its own.
    """
    _check_budget(budget)
    fitted: tuple[int, int, Allocation, int] | None = None
    for decoder_bits, embedding_bits in _UNIFORM_RUNGS:
        allocation = uniform_allocation(spec, decoder_bits, embedding_bits)
        size = file_nbytes(spec, allocation)
        if size <= budget:
            fitted = (decoder_bits, embedding_bits, allocation, size)
    if fitted is None:
        raise ValueError("no uniform Allocation fits the Budget")
    decoder_bits, embedding_bits, allocation, size = fitted
    return UniformBaseline(
        allocation=allocation,
        decoder_bits=decoder_bits,
        embedding_bits=embedding_bits,
        file_bytes=size,
        unspent_bytes=budget - size,
    )


def _cbc() -> pulp.COIN_CMD:
    solver = pulp.COIN_CMD(
        msg=False,
        threads=1,
        randomSeed=1,
        options=["randomCbcSeed 1"],
    )
    if not solver.available():
        raise RuntimeError("CBC is not available; install bitbudget with the pulp CBC extra")
    return solver


def _require_optimal(stats: pulp.LpSolveStats, *, integer_objective: bool = True) -> None:
    if stats.has_solution and stats.status == pulp.LpSolveStatus.Optimal:
        return
    # CBC reports a zero objective as "optimal within gap tolerance". The bound
    # still has to meet the incumbent, which is a proof for this integer model.
    if (
        stats.has_solution
        and stats.status == pulp.LpSolveStatus.GapLimit
        and stats.objective is not None
        and stats.best_bound is not None
    ):
        gap = abs(stats.objective - stats.best_bound)
        if gap <= 1e-5:
            return
        # A binary that is 0.9999998 makes a large integer objective miss the
        # proven bound by a fraction. The nearest integer is the incumbent.
        incumbent = round(stats.objective)
        if integer_objective and abs(stats.objective - incumbent) <= 0.1 and abs(incumbent - stats.best_bound) <= 0.5:
            return
    raise RuntimeError(f"CBC did not prove an optimal Allocation ({stats.status.name})")


def _rank_expr(
    unit: Unit,
    choice: Mapping[tuple[str, int], pulp.LpVariable],
) -> pulp.LpAffineExpression:
    return pulp.lpSum(
        rank * choice[unit.name, bits] for rank, bits in enumerate(unit.allowed_bits())
    )


def _order_identical_units(
    model: pulp.LpProblem,
    problem: _Problem,
    units: tuple[Unit, ...],
    choice: Mapping[tuple[str, int], pulp.LpVariable],
) -> None:
    """Earlier identical Units take a bit-width that is no higher than a later one.

    Swapping two Units with the same damages and the same byte costs does not
    change the sum or the file size, and the earlier Unit is the one the
    tie-break keeps at the lower width. The order removes that symmetry.
    """
    groups: dict[tuple[object, ...], list[Unit]] = {}
    for unit in units:
        groups.setdefault(_unit_signature(problem, unit), []).append(unit)
    pair = 0
    for group in groups.values():
        for earlier, later in zip(group, group[1:]):
            model += (
                _rank_expr(earlier, choice) <= _rank_expr(later, choice),
                f"order_{pair}",
            )
            pair += 1


def _lex_objective(
    units: tuple[Unit, ...] | list[Unit],
    choice: Mapping[tuple[str, int], pulp.LpVariable],
) -> pulp.LpAffineExpression:
    terms: list[pulp.LpAffineExpression] = []
    last = len(units) - 1
    for index, unit in enumerate(units):
        weight = _LEX_BASE ** (last - index)
        for rank, bits in enumerate(unit.allowed_bits()):
            terms.append(rank * weight * choice[unit.name, bits])
    return pulp.lpSum(terms)


def _assign_bits(
    units: tuple[Unit, ...],
    choice: Mapping[tuple[str, int], pulp.LpVariable],
    chosen: Mapping[str, int],
) -> None:
    for unit in units:
        picked = chosen[unit.name]
        for bits in unit.allowed_bits():
            choice[unit.name, bits].varValue = 1.0 if bits == picked else 0.0


def _sorted_identical(
    problem: _Problem,
    units: tuple[Unit, ...],
    chosen: Mapping[str, int],
) -> dict[str, int]:
    """Give earlier identical Units the lower bit-widths. Cost and damage stay put."""
    updated = dict(chosen)
    groups: dict[tuple[object, ...], list[Unit]] = {}
    for unit in units:
        signature = _unit_signature(problem, unit)
        groups.setdefault(signature, []).append(unit)
    for group in groups.values():
        order = group[0].allowed_bits()
        widths = sorted((updated[unit.name] for unit in group), key=order.index)
        for unit, bits in zip(group, widths):
            updated[unit.name] = bits
    return updated


def _unit_signature(problem: _Problem, unit: Unit) -> tuple[object, ...]:
    return (
        unit.allowed_bits(),
        tuple(problem.damage[unit.name][bits] for bits in unit.allowed_bits()),
        tuple(problem.extra[unit.name][bits] for bits in unit.allowed_bits()),
    )


def _snap_choice(
    units: tuple[Unit, ...],
    choice: Mapping[tuple[str, int], pulp.LpVariable],
) -> None:
    """Replace a near-integer CBC point with exact 0/1 values for the next start."""
    for unit in units:
        picked = _one_width(unit, choice)
        for bits in unit.allowed_bits():
            choice[unit.name, bits].varValue = 1.0 if bits == picked else 0.0


def _one_width(unit: Unit, choice: Mapping[tuple[str, int], pulp.LpVariable]) -> int:
    picked: list[int] = []
    for bits in unit.allowed_bits():
        value = choice[unit.name, bits].value()
        if value is None or not math.isfinite(value):
            raise RuntimeError(f"CBC did not assign one bit-width to {unit.name}")
        if abs(value - 1.0) <= 1e-4:
            picked.append(bits)
        elif abs(value) > 1e-4:
            raise RuntimeError(f"CBC returned a fractional bit-width for {unit.name}")
    if len(picked) != 1:
        raise RuntimeError(f"CBC did not assign one bit-width to {unit.name}")
    return picked[0]


def _read_bits(
    units: tuple[Unit, ...],
    choice: Mapping[tuple[str, int], pulp.LpVariable],
) -> dict[str, int]:
    return {unit.name: _one_width(unit, choice) for unit in units}


def _sum_damage(problem: _Problem, chosen: Mapping[str, int]) -> float:
    total = 0.0
    for unit in problem.spec.units():
        total += problem.damage[unit.name][chosen[unit.name]]
    return total


def _sum_extra(problem: _Problem, chosen: Mapping[str, int]) -> int:
    return sum(problem.extra[name][bits] for name, bits in chosen.items())


def _greedy_step(
    units: tuple[Unit, ...],
    chosen: Mapping[str, int],
    problem: _Problem,
) -> tuple[str, int] | None:
    free: list[tuple[int, str, int]] = []
    costly: list[tuple[float, int, str, int]] = []
    for index, unit in enumerate(units):
        allowed = unit.allowed_bits()
        current = chosen[unit.name]
        rung = allowed.index(current)
        if rung == 0:
            continue
        lower = allowed[rung - 1]
        delta = problem.damage[unit.name][lower] - problem.damage[unit.name][current]
        saved = problem.extra[unit.name][current] - problem.extra[unit.name][lower]
        if saved <= 0:
            continue
        if delta <= 0:
            free.append((index, unit.name, lower))
        else:
            costly.append((delta / saved, index, unit.name, lower))
    if free:
        free.sort()
        _index, name, lower = free[0]
        return name, lower
    if not costly:
        return None
    costly.sort()
    _ratio, _index, name, lower = costly[0]
    return name, lower


def _finish(problem: _Problem, allocation: Allocation) -> SolvedAllocation:
    size = file_nbytes(problem.spec, allocation)
    chosen = {unit.name: allocation.bit_width(unit) for unit in problem.spec.units()}
    reconstructed = problem.base + _sum_extra(problem, chosen)
    if size != reconstructed:
        raise RuntimeError("byte costs do not add up to the serialized file")
    if size > problem.budget:
        raise RuntimeError("solver returned an Allocation over the Budget")
    return SolvedAllocation(
        allocation=allocation,
        objective=_sum_damage(problem, chosen),
        file_bytes=size,
        unspent_bytes=problem.budget - size,
    )


def _prepare(
    spec: ModelSpec,
    budget: int,
    damage: Mapping[str, Mapping[int, float]],
) -> _Problem:
    _check_budget(budget)
    cleaned = _validate_damage(spec, damage)
    base, extra = _byte_costs(spec)
    if budget < base:
        raise ValueError("no Allocation fits the Budget")
    return _Problem(spec=spec, budget=budget, damage=cleaned, base=base, extra=extra)


def _check_budget(budget: int) -> None:
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("the Budget is a whole number of bytes")
    if budget < 0:
        raise ValueError("no Allocation fits the Budget")


def _validate_damage(
    spec: ModelSpec,
    damage: Mapping[str, Mapping[int, float]],
) -> dict[str, dict[int, float]]:
    cleaned: dict[str, dict[int, float]] = {}
    for unit in spec.units():
        try:
            row = damage[unit.name]
        except KeyError as exc:
            raise ValueError(f"damage is missing {unit.name}") from exc
        cleaned_row: dict[int, float] = {}
        for bits in unit.allowed_bits():
            try:
                raw = row[bits]
            except KeyError as exc:
                raise ValueError(f"damage is missing {unit.name} at {bits} bits") from exc
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError(f"damage for {unit.name} at {bits} bits is not finite")
            cleaned_row[bits] = number
        cleaned[unit.name] = cleaned_row
    return cleaned


@functools.lru_cache(maxsize=4)
def _byte_costs(spec: ModelSpec) -> tuple[int, dict[str, dict[int, int]]]:
    """Minimum file size, and extra bytes above each Unit's cheapest width.

    The extras are non-negative and sum with the minimum to ``file_nbytes``.
    """
    units = spec.units()
    reference = {unit.name: unit.allowed_bits()[-1] for unit in units}
    reference_file = file_nbytes(spec, Allocation(reference))
    delta: dict[str, dict[int, int]] = {}
    for unit in units:
        delta[unit.name] = {}
        for bits in unit.allowed_bits():
            if bits == reference[unit.name]:
                delta[unit.name][bits] = 0
                continue
            trial = dict(reference)
            trial[unit.name] = bits
            delta[unit.name][bits] = file_nbytes(spec, Allocation(trial)) - reference_file
    cheapest = {
        unit.name: min(unit.allowed_bits(), key=lambda bits: delta[unit.name][bits])
        for unit in units
    }
    base = reference_file + sum(delta[unit.name][cheapest[unit.name]] for unit in units)
    extra = {
        unit.name: {
            bits: delta[unit.name][bits] - delta[unit.name][cheapest[unit.name]]
            for bits in unit.allowed_bits()
        }
        for unit in units
    }
    return base, extra

