"""Certify the CBC solutions using exact integer arithmetic on the stored KLs.

For any nonnegative byte price, every feasible allocation costs at least
the sum of the minimum priced rows minus price times budget. Enumerate all
deviations from those minima that can still match or improve the incumbent.
"""

import json
import hashlib
import struct
from pathlib import Path

from bitbudget import QWEN_0_5B as spec, Allocation, file_nbytes
from bitbudget.damage import damage_map, predicted_kl, write_json
from bitbudget.search import _byte_costs
from bitbudget.serialize import MAGIC, _header_bytes
from bitbudget.sweep import spec_budgets


PACKED_WEIGHTS = Path(".venv/benchmark/weights")
VERIFY_BLOCK_SIZE = 1 << 20


def certify(table, budget, allocation):
    base, extra = _byte_costs(spec)
    units = spec.units()
    size = [extra[u.name] for u in units]
    # All binary64 denominators are powers of two. The extra low bits
    # give the price search sub-ULP resolution even for very large files.
    scale = max(x.as_integer_ratio()[1] for row in table.values() for x in row.values()) << 40
    damage = [{b: int(x * scale) for b, x in table[u.name].items()} for u in units]
    incumbent = tuple(allocation.bit_width(u) for u in units)
    incumbent_size = file_nbytes(spec, allocation)
    assert incumbent_size == base + sum(row[b] for row, b in zip(size, incumbent, strict=True)) <= budget
    objective = sum(row[b] for row, b in zip(damage, incumbent, strict=True))
    examined = 0
    found = False
    for emb in units[0].allowed_bits():
        limit = budget - base - size[0][emb]
        if limit < 0:
            continue
        lo, hi = 0, scale
        while lo < hi:
            price = (lo + hi) // 2
            used = sum(s[min(d, key=lambda b: d[b] + price*s[b])]
                       for s, d in zip(size[1:], damage[1:], strict=True))
            if used <= limit:
                hi = price
            else:
                lo = price + 1
        price = hi
        lower = damage[0][emb] - price*limit
        bits = [emb]
        moves = []
        slack = limit
        for i in range(1, len(units)):
            cost = {b: v + price*size[i][b] for b, v in damage[i].items()}
            picked = min(cost, key=cost.get)
            bits.append(picked)
            lower += cost[picked]
            slack -= size[i][picked]
            for b in cost:
                if b != picked:
                    moves.append((cost[b]-cost[picked], i, b, size[i][b]-size[i][picked]))
        if lower > objective:
            continue
        moves = sorted(move for move in moves if move[0] <= objective-lower)
        original = tuple(bits)

        def visit(start, remaining, gap):
            nonlocal examined, found
            examined += 1
            if remaining >= 0 and price*remaining <= gap:
                candidate = (objective - gap + price*remaining, budget-remaining, tuple(bits))
                assert candidate >= (objective, incumbent_size, incumbent), (budget, candidate)
                if tuple(bits) == incumbent:
                    found = True
            for j in range(start, len(moves)):
                cost, i, b, diff = moves[j]
                if cost > gap:
                    break
                if bits[i] == original[i]:
                    bits[i] = b
                    visit(j+1, remaining-diff, gap-cost)
                    bits[i] = original[i]

        visit(0, slack, objective-lower)
    assert found
    return dict(budget=budget, file_bytes=incumbent_size, objective=objective/scale,
                assignments_examined=examined, verified=True)


def check_file(row, budget):
    allocation = Allocation({x["name"]: x["bits"] for x in row["bits"]})
    size = file_nbytes(spec, allocation)
    path = Path(row["path"])
    assert size == path.stat().st_size == row["st_size"] == row["file_bytes"] <= budget
    assert row["unspent_bytes"] == budget-size
    assert row["tokens"] == 584*255 and row["damage"] == row["held_out_kl"]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        header = _header_bytes(spec, allocation)
        expected = struct.pack("<4sI", MAGIC, len(header)) + header
        assert handle.read(len(expected)) == expected
        digest.update(expected)
        parts = [f"{i}-{allocation.bit_width(unit)}" for i, unit in enumerate(spec.units())]
        for part in [*parts, "fixed"]:
            with (PACKED_WEIGHTS / part).open("rb") as packed:
                for block in iter(lambda: packed.read(VERIFY_BLOCK_SIZE), b""):
                    if handle.read(len(block)) != block:
                        raise ValueError(f"{path}: payload differs from packed weight {part}")
                    digest.update(block)
        if handle.read(1):
            raise ValueError(f"{path}: payload has unexpected trailing bytes")
    return allocation, dict(file=path.as_posix(), size=size, sha256=digest.hexdigest())


def main():
    table = damage_map(json.loads(Path("results/tables.json").read_text()))
    sweep = json.loads(Path("results/sweep.json").read_text())
    assert sweep["complete"] and len(sweep["points"]) == 11
    rows = []
    files = []
    for b, point in zip(spec_budgets(spec)[0], sweep["points"][:-1], strict=True):
        assert point["budget"] == b
        for method in ("exact", "greedy", "uniform"):
            allocation, file = check_file(point[method], b)
            files.append(file)
            assert predicted_kl(spec, table, allocation) == point[method]["predicted_kl"]
            if method == "exact":
                rows.append(certify(table, b, allocation))
        print(rows[-1], flush=True)
    floor, file = check_file(sweep["points"][-1]["uniform"], spec_budgets(spec)[1])
    assert set(floor.bits.values()) == {16}
    files.append(file)
    write_json(Path("results/search_verification.json"), {
        "method": "Integer lower bounds and enumeration of all competitive assignments",
        "model": spec.name, "checks": rows, "files": files,
    })


if __name__ == "__main__":
    main()
