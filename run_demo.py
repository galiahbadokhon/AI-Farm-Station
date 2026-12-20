"""Run one week in the simulation and compare the agent with the baselines.

Usage:  python run_demo.py
"""
import csv
from pathlib import Path

from src.farm.models import FarmerInput
from src.farm.simulation import Scenario, run
from src.farm.baselines import timer_policy, threshold_policy
from src.agent.agent import FarmAgent

farmer = FarmerInput(season="winter", wanted_crops=["lettuce", "spinach"], weekly_budget_l=7.0,
                     last_season={1: "pak choi", 2: "radish"})

scenarios = [
    Scenario(name="normal"),
    Scenario(name="stuck sensor", fault={"zone": 2, "type": "stuck", "from_day": 2}),
    Scenario(name="budget cut", budget_cut={"day": 4, "new_budget": 4.0}),
]

agent = FarmAgent(farmer)
print("Crop plan:", agent.plan.crop, "| relaxed:", agent.plan.relaxed_rules)
print("\nSingle-week demo (seed=0):")
print(f"{'Scenario':<14}{'Policy':<11}{'Water (L)':>10}{'In range':>10}")
for sc in scenarios:
    for name, policy in [("timer", timer_policy), ("threshold", threshold_policy), ("agent", FarmAgent(farmer))]:
        r = run(sc, policy, crop_plan=agent.plan)
        in_range = f"{r['in_range_pct']}%" if r['in_range_pct'] is not None else "N/A"
        print(f"{sc.name:<14}{name:<11}{r['water_used_l']:>10}{in_range:>10}")

summary_path = Path(__file__).resolve().parent / "experiments" / "outputs" / "agent_summary.csv"
if summary_path.exists():
    with open(summary_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["seeds"] == "100"]
    print("\n100-seed averages (matches report, slides and poster):")
    print(f"{'Scenario':<20}{'Policy':<14}{'Water (L)':>16}{'In range (%)':>16}")
    for sc_name in ("normal", "stuck sensor", "noisy sensor", "missing readings", "mid-week budget cut"):
        for pol, label in [("timer", "timer"), ("threshold", "threshold"),
                           ("simple_check", "simple_check"), ("bayes_net", "agent")]:
            match = [r for r in rows if r["scenario"] == sc_name and r["policy"] == pol]
            if not match:
                continue
            r = match[0]
            w_sd = r.get("water_sd", "")
            ir_sd = r.get("in_range_sd", "")
            w_str = f"{float(r['water_l']):.2f} +/- {float(w_sd):.2f}" if w_sd else f"{float(r['water_l']):.2f}"
            ir_str = f"{float(r['in_range_pct']):.1f} +/- {float(ir_sd):.1f}" if (r['in_range_pct'] and ir_sd) else (r['in_range_pct'] or "N/A")
            print(f"{sc_name:<20}{label:<14}{w_str:>16}{ir_str:>16}")
