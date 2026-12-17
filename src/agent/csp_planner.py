"""Weighted CSP for two planting zones. Uses the shared crop database."""
from collections import deque
from itertools import product
from math import isfinite
from src.farm.models import ZONES, CropPlan, FarmerInput, load_crops


def _problem(farmer, crops):
    if not isfinite(farmer.weekly_budget_l) or farmer.weekly_budget_l < 0:
        raise ValueError('Water budget must be finite and nonnegative')
    # One compound variable per zone: (crop, week). Week indexes the shared model.
    domains = {z: [(c, w) for c in crops if farmer.season in crops[c].seasons
                   for w in ([1] if c == 'fallow' else range(1, 5))] for z in ZONES}
    def water(v):
        return crops[v[0]].water_by_week[v[1]-1]
    def compatible(a, b):
        return water(a) + water(b) <= farmer.weekly_budget_l + 1e-9
    def penalties(z, v):
        c = v[0]
        old = crops.get(farmer.last_season.get(z))
        # Prefer planting over fallow, then rotation and ranked preferences.
        return (int(c == 'fallow'),
                2 * int(c != 'fallow' and old is not None and old.family == crops[c].family)
                + (farmer.wanted_crops.index(c) if c in farmer.wanted_crops else len(farmer.wanted_crops))
                if c != 'fallow' else 0)
    def score(a):
        p = [penalties(z, v) for z, v in a.items()]
        return (sum(x[0] for x in p), sum(x[1] for x in p),
                sum(water(v) for v in a.values()), tuple(a[z] for z in ZONES))
    return domains, water, compatible, penalties, score


def _ac3(domains, compatible):
    queue = deque((i, j) for i in domains for j in domains if i != j)
    while queue:
        i, j = queue.popleft()
        kept = [a for a in domains[i] if any(compatible(a, b) for b in domains[j])]
        if len(kept) != len(domains[i]):
            domains[i] = kept
            if not kept:
                return False
            queue.extend((k, i) for k in domains if k not in (i, j))
    return True


def _result(a, farmer, crops, water):
    notes = []
    for z, (c, w) in a.items():
        old = crops.get(farmer.last_season.get(z))
        if c == 'fallow':
            notes.append(f'Zone {z}: fallow; season and shared water budget limit planting both zones.')
        elif old and old.family == crops[c].family:
            notes.append(f'Zone {z}: rotation preference relaxed ({old.family}).')
        if farmer.wanted_crops and c not in farmer.wanted_crops:
            notes.append(f'Zone {z}: preferred crop list relaxed; selected {c}.')
        elif farmer.wanted_crops and c != farmer.wanted_crops[0]:
            notes.append(f'Zone {z}: lower-ranked preference selected: {c}.')
    return CropPlan({z: a[z][0] for z in ZONES}, {z: a[z][1] for z in ZONES}, notes)


def solve(farmer, crops=None, method='csp'):
    """Return (CropPlan, statistics). All methods use identical constraints."""
    crops = load_crops(farmer.season) if crops is None else crops
    domains, water, compatible, penalties, score = _problem(farmer, crops)
    nodes = 0
    best = None
    if method == 'csp':
        _ac3(domains, compatible)
    if method == 'greedy':
        best = {}
        for z in ZONES:
            for v in sorted(domains[z], key=lambda v: (penalties(z, v), water(v), v)):
                nodes += 1
                if water(v) + sum(water(u) for u in best.values()) <= farmer.weekly_budget_l + 1e-9:
                    best[z] = v
                    break
    elif method in ('csp', 'plain'):
        def visit(a, d):
            nonlocal nodes, best
            if len(a) == len(ZONES):
                if best is None or score(a) < score(best):
                    best = a.copy()
                return
            remaining = [z for z in ZONES if z not in a]
            z = min(remaining, key=lambda z: len(d[z])) if method == 'csp' else remaining[0]
            values = d[z]
            if method == 'csp':
                # LCV: try values that rule out the fewest remaining choices.
                values = sorted(values, key=lambda v: sum(not compatible(v, u)
                    for k in remaining if k != z for u in d[k]))
            for v in values:
                nodes += 1
                if not all(compatible(v, u) for u in a.values()):
                    continue
                nd = d.copy()
                if method == 'csp':
                    for k in remaining:
                        if k != z:
                            nd[k] = [u for u in d[k] if compatible(v, u)]
                    if any(not nd[k] for k in remaining if k != z):
                        continue
                visit({**a, z: v}, nd)
        visit({}, domains)
    else:
        raise ValueError('Unknown method')
    if best is None or len(best) != len(ZONES):
        raise ValueError('No feasible plan; check fallow availability')
    return _result(best, farmer, crops, water), {'nodes': nodes, 'water_l': sum(water(v) for v in best.values()), 'score': score(best)[:2]}


def plan_crops(farmer: FarmerInput, crops=None) -> CropPlan:
    return solve(farmer, crops)[0]


def repair_plan(plan, farmer, crops=None):
    """Min-conflicts repair: change one zone at a time after a budget cut.

    Falls back to the complete solver if local repair cannot find a valid plan.
    """
    crops = load_crops(farmer.season) if crops is None else crops
    domains, water, compatible, penalties, score = _problem(farmer, crops)
    a = {z: (plan.crop[z], plan.planting_week[z]) for z in ZONES}
    if any(a[z] not in domains[z] for z in ZONES):
        return plan_crops(farmer, crops)
    def conflicts(b):
        return max(0, round(sum(water(v) for v in b.values()) - farmer.weekly_budget_l, 9))
    for _ in range(10):
        if conflicts(a) == 0:
            return _result(a, farmer, crops, water)
        candidates = [{**a, z: v} for z in ZONES for v in domains[z]]
        b = min(candidates, key=lambda b: (conflicts(b), score(b)))
        if conflicts(b) >= conflicts(a):
            break
        a = b
    return plan_crops(farmer, crops)
