"""Logic safety rules (Chapters 8-9).                                 Owner: Remas

Horn clauses, for example:
  TankOK & ~Wet(z) => Allowed(z)
Forward chaining:  facts -> which zones are Allowed(z). Allowed only permits; A* decides.
Backward chaining: answer "why was zone z (not) watered?"

TODO (Remas):
  1. Store rules as (premises, conclusion) pairs
  2. Forward chaining over the facts of the day
  3. Backward chaining that returns the chain of rules used
  4. Test: the agent never waters a zone that is not Allowed

PLACEHOLDER below: allows a zone when the tank has water and the soil is not wet.
"""
from src.farm.models import ZONES, TARGET_HIGH


def allowed_zones(moisture_estimate: dict, tank_l: float) -> dict:
    tank_ok = tank_l > 0.25
    return {z: tank_ok and moisture_estimate[z] <= TARGET_HIGH for z in ZONES}


def explain(zone: int, moisture_estimate: dict, tank_l: float) -> str:
    if tank_l <= 0.25:
        return f"Zone {zone} not allowed: tank is low ({tank_l} L)."
    if moisture_estimate[zone] > TARGET_HIGH:
        return f"Zone {zone} not allowed: soil is already wet ({moisture_estimate[zone]:.0f}%)."
    return f"Zone {zone} allowed: tank OK and soil not wet."
