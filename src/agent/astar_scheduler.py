"""A* watering scheduler (Chapters 3-4).                              Owner: Remas

State:   (day, moisture level zone 1, moisture level zone 2, budget left, tank left)
Actions: 0, 0.25 or 0.5 L per allowed zone per day
Goal:    day 7 with both zones in range (40-60%)
Cost:    litres used + 1 L penalty per zone-day out of range
h(n):    litres needed to lift each dry zone to 40% (0 if in range or wet); admissible

Use the same soil model as the simulation:
  next = moisture - loss + litres * GAIN_PER_LITRE   (see src/farm/simulation.py)

TODO (Remas):
  1. A* with a priority queue (heapq), returning the 7-day plan
  2. Only use actions for zones in allowed
  3. Count nodes expanded and runtime
  4. Baseline: uniform-cost search (same code with h = 0)
  5. Replan every morning; return only today's dose

PLACEHOLDER below: waters a dry allowed zone with 0.5 L (like a threshold rule).
"""
from src.farm.models import ZONES, TARGET_LOW


def plan_watering(moisture_estimate: dict, allowed: dict, budget_left: float, tank_l: float, days_left: int) -> dict:
    water = {}
    for z in ZONES:
        water[z] = 0.5 if (allowed[z] and moisture_estimate[z] < TARGET_LOW + 5) else 0.0
    return water
