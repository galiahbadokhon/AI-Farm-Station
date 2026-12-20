"""A* against uniform-cost search, inside the full agent.             Owner: Remas

Every morning the agent asks the scheduler for a plan. Here the same planning problem is
solved twice, by A* and by UCS (h = 0), and the A* answer is used. The script also checks
the logic rules: no dose on soil above 60%, and no dose larger than the tank or budget.

Usage:  python -m experiments.run_astar_experiments          (100 seeds, about 90 s)
        python -m experiments.run_astar_experiments 10       (10 seeds)
Output: experiments/outputs/astar_vs_ucs.csv and a summary on the screen
"""
import csv
import sys
import time
from pathlib import Path

import src.agent.agent as agent_mod
from src.agent.astar_scheduler import plan_week
from src.agent.logic_rules import allowed_zones
from src.farm.models import ZONES, FarmerInput
from src.farm.simulation import FarmSim
from experiments.run_experiments import scenarios

SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT = Path(__file__).resolve().parent / 'outputs' / 'astar_vs_ucs.csv'
rows, weeks = [], []
t0 = time.perf_counter()
orig_plan_watering = agent_mod.plan_watering
try:
    for seed in range(SEEDS):
        for sc in scenarios(seed):
            def planner(moisture, allowed, budget_left, tank_l, days_left, **kw):
                res = {}
                for m in ('astar', 'ucs'):
                    t = time.perf_counter()
                    p = plan_week(moisture, allowed, budget_left, tank_l, days_left, method=m, **kw)
                    res[m] = (p, (time.perf_counter() - t) * 1000)
                a, u = res['astar'][0], res['ucs'][0]
                rows.append(dict(scenario=sc.name, seed=seed, astar_nodes=a.expanded, ucs_nodes=u.expanded,
                                 astar_ms=round(res['astar'][1], 3), ucs_ms=round(res['ucs'][1], 3),
                                 astar_cost=a.cost_l, ucs_cost=u.cost_l, strict=a.strict,
                                 same_first=a.schedule[0] == u.schedule[0]))
                return a.schedule[0]
            agent_mod.plan_watering = planner
            sim = FarmSim(sc)
            farmer = FarmerInput(season="winter", wanted_crops=["lettuce", "spinach"],
                                 weekly_budget_l=sc.weekly_budget_l, last_season={1: "pak choi", 2: "radish"})
            ag = agent_mod.FarmAgent(farmer)
            wet = over = 0
            for _ in range(sc.days):
                r = sim.read()
                act = ag(r, {"budget_left": sim.budget_left, "days_left": sc.days - sim.day + 1,
                             "next_week_budget_l": sc.weekly_budget_l})
                true = dict(sim.moisture)
                wet += sum(act.water_l[z] > 0 and true[z] > 60 for z in ZONES)
                over += sum(act.water_l.values()) > min(sim.tank, sim.budget_left) + 1e-9
                sim.step(act)
            weeks.append(dict(scenario=sc.name, seed=seed, doses_on_wet_soil=wet, over_limit_days=over))
finally:
    agent_mod.plan_watering = orig_plan_watering

OUT.parent.mkdir(exist_ok=True)
with open(OUT, 'w', newline='') as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
n = len(rows)
A, U = sum(r['astar_nodes'] for r in rows), sum(r['ucs_nodes'] for r in rows)
print(f"decisions {n}  equal cost {sum(r['astar_cost']==r['ucs_cost'] for r in rows)}  same first action {sum(r['same_first'] for r in rows)}")
print(f"A* nodes {A}  UCS nodes {U}  fewer {100*(1-A/U):.1f}%")
for flag in (True, False):
    g = [r for r in rows if r['strict'] == flag]
    if g:
        a, u = sum(r['astar_nodes'] for r in g), sum(r['ucs_nodes'] for r in g)
        print(f"  strict={flag}: {len(g)} decisions ({100*len(g)/n:.1f}%), A* {a}, UCS {u}, fewer {100*(1-a/u):.1f}%")
print(f"A* ms total {sum(r['astar_ms'] for r in rows):.0f} (mean {sum(r['astar_ms'] for r in rows)/n:.2f})  UCS ms total {sum(r['ucs_ms'] for r in rows):.0f} (mean {sum(r['ucs_ms'] for r in rows)/n:.2f})")
print(f"doses on wet soil {sum(w['doses_on_wet_soil'] for w in weeks)}  days over tank/budget {sum(w['over_limit_days'] for w in weeks)}")
for name in dict.fromkeys(r['scenario'] for r in rows):
    g = [r for r in rows if r['scenario'] == name]
    a, u = sum(r['astar_nodes'] for r in g), sum(r['ucs_nodes'] for r in g)
    print(f"  {name:20} decisions {len(g):4}  relaxed {sum(not r['strict'] for r in g):4}  A* {a:7}  UCS {u:7}  fewer {100*(1-a/u):5.1f}%")
print(f"Total runtime: {time.perf_counter() - t0:.1f}s")
