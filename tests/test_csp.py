import pytest
from src.farm.models import FarmerInput, load_crops, ZONES
from src.agent.csp_planner import solve, repair_plan

CASES = [
    ('winter', 6, ['lettuce','spinach']), ('winter', 4, ['radish']),
    ('winter', 3, ['lettuce','spinach']), ('winter', 0, ['lettuce']),
    ('winter', 1, ['spinach']), ('winter', 3.92, ['pak choi']),
    ('spring', 10, ['basil']), ('spring', 4, ['spinach']),
    ('spring', 0, ['radish']), ('spring', 7, ['lettuce']),
    ('summer', 15, ['basil']), ('summer', 6, ['basil']),
    ('summer', 5, ['lettuce']), ('summer', 0, ['basil']),
    ('autumn', 12, ['spinach']), ('autumn', 8, ['radish']),
    ('autumn', 3, ['pak choi']), ('autumn', 4, ['basil']),
    ('winter', 5, []), ('spring', 12, ['unknown crop']),
]

@pytest.mark.parametrize('season,budget,wanted', CASES)
def test_case(season, budget, wanted):
    f = FarmerInput(season, wanted, budget, {1:'lettuce',2:'radish'})
    crops = load_crops(season)
    p, stats = solve(f, crops)
    baseline, plain = solve(f, crops, 'plain')
    assert stats['score'] == plain['score']
    assert stats['water_l'] <= budget + 1e-9
    assert all(season in crops[p.crop[z]].seasons for z in ZONES)
    assert all(1 <= p.planting_week[z] <= 4 for z in ZONES)
    assert p == baseline
    cut = FarmerInput(season, wanted, budget * .7, f.last_season)
    repaired = repair_plan(p, cut, crops)
    assert sum(crops[repaired.crop[z]].water_by_week[repaired.planting_week[z]-1] for z in ZONES) <= cut.weekly_budget_l + 1e-9
