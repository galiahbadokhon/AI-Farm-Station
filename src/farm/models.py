"""Shared data formats used by every module.

Everyone builds against these classes, so the modules fit together.
Owner: Ghalia. Change them only after agreeing with the team.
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


def load_crops(path: str | Path = Path(__file__).resolve().parents[2] / "data" / "crops.json") -> dict[str, Crop]:
    raw = json.loads(Path(path).read_text())["crops"]
    return {name: Crop(name=name, **info) for name, info in raw.items()}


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
