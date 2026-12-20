"""Farm simulation: soil model, tank, 7-day loop, fault and symptom injection.

Owner: Galiah.
Soil model (Report 3): next moisture = moisture - daily loss + water added.

Link to the crop data (data/crops.json):
  A crop's daily water need in litres, times GAIN_PER_LITRE, is the moisture it removes
  per day. For the winter crops (FAO-56 Kc, ETo 5 mm/day, 0.08 m2 zone) this is
  5.6-8.4 % per day from planting to full size, so BASE_LOSS (6 %) and HOT_LOSS (9 %)
  bracket it. The Bayesian network (bayes_net.py) relies on these two values, so they
  stay fixed; tests/test_simulation.py checks they still match the crop data.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from .models import ZONES, TARGET_LOW, TARGET_HIGH, Reading, Action

GAIN_PER_LITRE = 20.0      # +20% moisture per litre (0.5 L -> +10%)
BASE_LOSS = 6.0            # % lost per normal day
HOT_LOSS = 9.0             # % lost per hot day
FAULT_TYPES = ("stuck", "out_of_range", "missing", "noisy")
SYMPTOM_CAUSES = ("water_stress", "disease", "nutrient_lack")
SYMPTOM_NAMES = ("wilting", "yellowing", "leaf_spots")
# Independent emission distribution (intentionally different from bayes_net.LOOKS
# so symptom evaluation is not circular).
SIM_SYMPTOM_WEIGHTS = {
    "water_stress": (0.65, 0.20, 0.15),
    "disease": (0.20, 0.30, 0.50),
    "nutrient_lack": (0.15, 0.65, 0.20),
}


@dataclass
class Scenario:
    name: str = "normal"
    days: int = 7
    weekly_budget_l: float = 7.0
    tank_l: float = 10.0
    start_moisture: dict = field(default_factory=lambda: {1: 50.0, 2: 45.0})
    hot_days: tuple = (3, 4)
    fault: Optional[dict] = None            # e.g. {"zone": 2, "type": "stuck", "from_day": 2}
    budget_cut: Optional[dict] = None       # e.g. {"day": 4, "new_budget": 4.0}
    seed: int = 0


@dataclass
class DayLog:
    day: int
    true_moisture: dict
    reported: dict
    watered: dict
    tank_l: float
    budget_left: float
    in_range: dict


class FarmSim:
    def __init__(self, sc: Scenario):
        self.sc = sc
        self.rng = random.Random(sc.seed)
        self.moisture = dict(sc.start_moisture)
        self.tank = sc.tank_l
        self.budget_left = sc.weekly_budget_l
        self.day = 1
        self.stuck_value: dict[int, float] = {}
        self.symptom_cause = self.rng.choice(SYMPTOM_CAUSES)
        self.symptom_shown: Optional[str] = None
        self._budget_cut_applied = False
        self._cached_day: Optional[int] = None
        self._cached_reported: Optional[dict[int, Optional[float]]] = None
        self.log: list[DayLog] = []

    def _apply_budget_cut(self) -> None:
        if (self.sc.budget_cut and not self._budget_cut_applied
                and self.day == self.sc.budget_cut["day"]):
            used = self.sc.weekly_budget_l - self.budget_left
            self.budget_left = max(0.0, self.sc.budget_cut["new_budget"] - used)
            self._budget_cut_applied = True

    def _generate_day4_symptom(self) -> str:
        """Choose cause based on actual moisture and emit a symptom from SIM_SYMPTOM_WEIGHTS."""
        stressed = any(not (TARGET_LOW <= self.moisture[z] <= TARGET_HIGH) for z in ZONES)
        cause_weights = (0.60, 0.20, 0.20) if stressed else (0.15, 0.425, 0.425)
        self.symptom_cause = self.rng.choices(SYMPTOM_CAUSES, weights=cause_weights)[0]
        self.symptom_shown = self.rng.choices(
            SYMPTOM_NAMES, weights=SIM_SYMPTOM_WEIGHTS[self.symptom_cause]
        )[0]
        return self.symptom_shown

    # ---- sensing ----
    def _sensor(self, z: int) -> Optional[float]:
        true = self.moisture[z]
        f = self.sc.fault
        if not f or f["zone"] != z or self.day < f.get("from_day", 1):
            return round(true + self.rng.gauss(0, 1.0), 1)          # small normal noise
        t = f["type"]
        if t == "stuck":
            self.stuck_value.setdefault(z, round(true, 1))
            return self.stuck_value[z]
        if t == "out_of_range":
            return self.rng.choice([-5.0, 130.0])
        if t == "missing":
            return None
        return round(true + self.rng.gauss(0, 12.0), 1)            # noisy

    def read(self) -> Reading:
        self._apply_budget_cut()
        if self._cached_day != self.day or self._cached_reported is None:
            self._cached_reported = {z: self._sensor(z) for z in ZONES}
            self._cached_day = self.day
            if self.day == 4:
                self.symptom_shown = self._generate_day4_symptom()
        symptom = self.symptom_shown if self.day == 4 else None
        return Reading(day=self.day, moisture=dict(self._cached_reported),
                       tank_l=round(self.tank, 2), symptom=symptom)

    # ---- acting ----
    def step(self, action: Action) -> DayLog:
        self._apply_budget_cut()
        if self._cached_day == self.day and self._cached_reported is not None:
            reported = dict(self._cached_reported)
        else:
            reported = {z: self._sensor(z) for z in ZONES}
        watered = {}
        for z in ZONES:
            want = max(0.0, action.water_l.get(z, 0.0))
            give = min(want, self.tank, self.budget_left)          # can't use water we don't have
            self.tank -= give
            self.budget_left -= give
            watered[z] = round(give, 2)
            loss = HOT_LOSS if self.day in self.sc.hot_days else BASE_LOSS
            self.moisture[z] = min(100.0, max(0.0, self.moisture[z] - loss + give * GAIN_PER_LITRE))
        entry = DayLog(self.day, {z: round(m, 1) for z, m in self.moisture.items()}, reported, watered,
                       round(self.tank, 2), round(self.budget_left, 2),
                       {z: TARGET_LOW <= m <= TARGET_HIGH for z, m in self.moisture.items()})
        self.log.append(entry)
        self._cached_day = None
        self._cached_reported = None
        self.day += 1
        return entry


def run(sc: Scenario, policy: Callable[[Reading, dict], Action],
        crop_plan=None) -> dict:
    """Run one scenario with a policy and return summary metrics."""
    sim = FarmSim(sc)
    for _ in range(sc.days):
        reading = sim.read()
        info = {"budget_left": sim.budget_left, "days_left": sc.days - sim.day + 1}
        sim.step(policy(reading, info))
    plan = crop_plan if crop_plan is not None else getattr(policy, "plan", None)
    active = [z for z in ZONES
              if plan is None or str(plan.crop.get(z, "")).lower() not in ("fallow", "none", "")]
    zone_days_all = len(sim.log) * len(ZONES)
    in_range_all_pct = round(100 * sum(sum(d.in_range.values()) for d in sim.log) / zone_days_all, 1)
    if active:
        zone_days_planted = len(sim.log) * len(active)
        in_range_pct = round(
            100 * sum(sum(d.in_range[z] for z in active) for d in sim.log) / zone_days_planted, 1
        )
    else:
        in_range_pct = None
    return {
        "scenario": sc.name,
        "water_used_l": round(sum(sum(d.watered.values()) for d in sim.log), 2),
        "in_range_pct": in_range_pct,
        "in_range_all_pct": in_range_all_pct,
        "planted_zones": len(active),
        "log": sim.log,
        "symptom_cause": sim.symptom_cause,
        "symptom_shown": sim.symptom_shown,
    }
