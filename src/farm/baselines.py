"""Simple baselines the agent is compared against (Report 1 and 3).
Owner: Ghalia.
"""
from .models import ZONES, TARGET_LOW, Action


def timer_policy(reading, info) -> Action:
    """Give each zone 0.5 L every morning, whatever the soil says."""
    return Action(water_l={z: 0.5 for z in ZONES}, reasons=["timer: 0.5 L every morning"])


def threshold_policy(reading, info) -> Action:
    """Water 0.5 L when the reading is below 40%. Trusts the sensor blindly."""
    water = {}
    for z in ZONES:
        m = reading.moisture[z]
        water[z] = 0.5 if (m is not None and m < TARGET_LOW) else 0.0
    return Action(water_l=water, reasons=["threshold: water if reading < 40%"])
