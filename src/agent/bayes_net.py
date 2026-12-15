"""Bayesian network sensor checker (Chapters 13-14).                  Owner: Ghala

Network (Report 3):
  PrevMoisture, Watering -> TrueMoisture (5 levels)
  TrueMoisture, SensorFault -> Reading
  TrueMoisture -> WaterStress
  WaterStress, Disease, NutrientLack -> Symptom
CPTs hand-set from sensor and crop guides. Inference: variable elimination.

Decisions:
  P(fault) > 0.5          -> use the moisture estimate instead of the reading
  top level prob < 0.6    -> unsure: minimum safe dose + alert the farmer

TODO (Ghala):
  1. Write the CPTs (as Python dicts) and variable elimination
  2. Use the current and previous 3 readings (Report 1)
  3. Rank symptom causes; check the true cause is in the top two
  4. Baseline: simple range and stuck-value check

PLACEHOLDER below: trusts every reading unless it is missing or outside 0-100.
"""
from src.farm.models import ZONES, BeliefResult, Reading


def check_readings(reading: Reading, history: list[Reading], last_watering: dict) -> BeliefResult:
    fault, est, unsure = {}, {}, {}
    for z in ZONES:
        m = reading.moisture[z]
        prev = next((r.moisture[z] for r in reversed(history) if r.moisture[z] is not None and 0 <= r.moisture[z] <= 100), 50.0)
        bad = m is None or not (0 <= m <= 100)
        fault[z] = 0.9 if bad else 0.1
        est[z] = prev if bad else m
        unsure[z] = bad
    causes = [("water_stress", 0.34), ("disease", 0.33), ("nutrient_lack", 0.33)] if reading.symptom else []
    return BeliefResult(fault_prob=fault, moisture_estimate=est, unsure=unsure, ranked_causes=causes)
