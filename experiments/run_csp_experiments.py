"""Run from repository root: python -m experiments.run_csp_experiments"""
import csv
from pathlib import Path
from time import perf_counter
from src.farm.models import FarmerInput, load_crops
from src.agent.csp_planner import solve
# Keep the same 20 cases as the tests without requiring pytest here.
import runpy
CASES = runpy.run_path('tests/test_csp.py')['CASES']
rows = []
for i, (season, budget, wanted) in enumerate(CASES, 1):
    f = FarmerInput(season, wanted, budget, {1:'lettuce',2:'radish'})
    crops = load_crops(season)
    for method in ('csp','plain','greedy'):
        start = perf_counter()
        p, s = solve(f, crops, method)
        elapsed = (perf_counter()-start)*1000
        rows.append(dict(case=i, season=season, budget_l=budget, wanted=';'.join(wanted), method=method,
            zone1=p.crop[1], week1=p.planting_week[1], zone2=p.crop[2], week2=p.planting_week[2],
            water_l=s['water_l'], fallow=s['score'][0], soft_penalty=s['score'][1], nodes=s['nodes'], ms=round(elapsed,4),
            hard_ok=s['water_l']<=budget+1e-9 and all(season in crops[c].seasons for c in p.crop.values()), notes='; '.join(p.relaxed_rules)))
out = Path('experiments/outputs/csp_results.csv')
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
print(f'Wrote {len(rows)} results to {out}')
