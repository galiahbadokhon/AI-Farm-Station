"""Shared data formats used by every module.

Everyone builds against these classes, so the modules fit together.
Owner: Galiah. Change them only after agreeing with the team.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ZONES = (1, 2)
TARGET_LOW, TARGET_HIGH = 40.0, 60.0      # healthy moisture range (%), from Report 1
DOSES = (0.0, 0.25, 0.5)                  # litres per zone per day, from Report 3
LEVELS = ("very dry", "dry", "ok", "wet", "very wet")  # 5 moisture levels


def moisture_level(m: float) -> int:
    """Map a moisture percentage to one of 5 levels (0 = very dry ... 4 = very wet)."""
    if m < 30: return 0
    if m < TARGET_LOW: return 1
    if m <= TARGET_HIGH: return 2
    if m <= 70: return 3
    return 4


@dataclass
class Crop:
    name: str
    family: str
    seasons: list[str]
    water_by_week: list[float]


DATA = Path(__file__).resolve().parents[2] / "data" / "crops.json"


def load_crops(season: str = "winter", path: str | Path = DATA) -> dict[str, Crop]:
    """Load crops and compute weekly water need (L) for the season.

    Water per week = Kc x ETo (mm/day) x zone area (m2) x 7.  (1 mm on 1 m2 = 1 L)
    Week 1 = Kc ini, week 2 = development (given, or average of ini and mid), weeks 3-4 = Kc mid.
    """
    raw = json.loads(Path(path).read_text())
    eto, area = raw["eto_mm_per_day"][season], raw["zone_area_m2"]
    crops = {}
    for name, info in raw["crops"].items():
        kc = info["kc"]
        dev = kc.get("dev", (kc["ini"] + kc["mid"]) / 2)
        weekly = [round(k * eto * area * 7, 2) for k in (kc["ini"], dev, kc["mid"], kc["mid"])]
        crops[name] = Crop(name=name, family=info["family"], seasons=info["seasons"], water_by_week=weekly)
    return crops


@dataclass
class FarmerInput:
    """What the farmer types into the app (step 1 in the diagram)."""
    season: str
    wanted_crops: list[str]                 # preferences, in order
    weekly_budget_l: float                  # litres per week
    last_season: dict[int, str] = field(default_factory=dict)   # zone -> crop last season


@dataclass
class CropPlan:
    """Output of the CSP planner (step 2)."""
    crop: dict[int, str]                    # zone -> crop name
    planting_week: dict[int, int]           # zone -> week 1-4
    relaxed_rules: list[str] = field(default_factory=list)


@dataclass
class Reading:
    """One morning's readings (step 3). A sensor value may be None (missing)."""
    day: int
    moisture: dict[int, Optional[float]]    # zone -> reported moisture %
    tank_l: float
    symptom: Optional[str] = None           # e.g. "wilting"


@dataclass
class BeliefResult:
    """Output of the Bayesian network (step 4)."""
    fault_prob: dict[int, float]            # zone -> P(sensor fault)
    moisture_estimate: dict[int, float]     # zone -> trusted moisture %
    unsure: dict[int, bool]                 # zone -> estimate not confident
    ranked_causes: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class Action:
    """What the agent does today (step 7)."""
    water_l: dict[int, float]               # zone -> litres today
    reasons: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
