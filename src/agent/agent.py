"""The AI agent: connects all modules in the order of the diagram.  Owner: Galiah

Every morning:  readings -> Bayesian network -> logic rules -> A* -> action
Once a season:  farmer input -> CSP crop plan
"""
from src.farm.models import ZONES, Action, FarmerInput
from .csp_planner import plan_crops
from .bayes_net import check_readings
from .logic_rules import allowed_zones, explain
from .astar_scheduler import plan_watering


class FarmAgent:
    def __init__(self, farmer: FarmerInput):
        self.plan = plan_crops(farmer)                       # step 2
        self.weekly_budget_l = farmer.weekly_budget_l
        self.history = []
        self.last_watering = {z: 0.0 for z in ZONES}

    def __call__(self, reading, info) -> Action:
        budget_left = info["budget_left"]
        next_week = info.get("next_week_budget_l", self.weekly_budget_l)
        belief = check_readings(reading, self.history, self.last_watering)        # step 4
        allowed = allowed_zones(belief.moisture_estimate, reading.tank_l,
                                budget_left=budget_left, crop_plan=self.plan,
                                belief=belief)                                     # step 5
        water = plan_watering(belief.moisture_estimate, allowed, budget_left,
                              reading.tank_l, info["days_left"],
                              crop_plan=self.plan, belief=belief,
                              next_week_budget_l=next_week)                        # step 6
        alerts = []
        for z in ZONES:
            if belief.fault_prob[z] > 0.5:
                alerts.append(f"Zone {z}: sensor may be faulty (P={belief.fault_prob[z]:.2f}); using estimate.")
            if belief.unsure[z] and allowed[z]:
                alerts.append(f"Zone {z}: estimate uncertain; limited to safe dose within tank and budget.")
        if belief.ranked_causes:
            alerts.append("Symptom: likely causes " + ", ".join(c for c, _ in belief.ranked_causes[:2]))
        self.history.append(reading)
        self.last_watering = water
        reasons = [explain(z, belief.moisture_estimate, reading.tank_l,
                           budget_left=budget_left, crop_plan=self.plan, belief=belief)
                   for z in ZONES]
        return Action(water_l=water, reasons=reasons, alerts=alerts)               # step 7
