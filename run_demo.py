"""Run one week in the simulation and compare the agent with the baselines.

Usage:  python run_demo.py
"""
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
print(f"\n{'Scenario':<14}{'Policy':<11}{'Water (L)':>10}{'In range':>10}")
for sc in scenarios:
    for name, policy in [("timer", timer_policy), ("threshold", threshold_policy), ("agent", FarmAgent(farmer))]:
        r = run(sc, policy)
        print(f"{sc.name:<14}{name:<11}{r['water_used_l']:>10}{r['in_range_pct']:>9}%")
