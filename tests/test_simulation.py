from src.farm.models import Action
from src.farm.simulation import FarmSim, Scenario, run
from src.farm.baselines import timer_policy


def test_soil_model_adds_and_loses_water():
    sim = FarmSim(Scenario(start_moisture={1: 50.0, 2: 50.0}, hot_days=()))
    sim.step(Action(water_l={1: 0.5, 2: 0.0}))
    assert sim.moisture[1] == 50 - 6 + 10
    assert sim.moisture[2] == 50 - 6


def test_never_uses_more_than_budget():
    r = run(Scenario(weekly_budget_l=2.0), timer_policy)
    assert r["water_used_l"] <= 2.0


def test_missing_fault_returns_none():
    sim = FarmSim(Scenario(fault={"zone": 1, "type": "missing", "from_day": 1}))
    assert sim.read().moisture[1] is None


def test_crop_water_from_fao_kc():
    from src.farm.models import load_crops
    winter = load_crops("winter")
    # lettuce mid-season: Kc 1.0 x ETo 5 mm/day x 0.08 m2 x 7 days = 2.8 L
    assert winter["lettuce"].water_by_week[3] == 2.8
    assert winter["fallow"].water_by_week == [0.0, 0.0, 0.0, 0.0]
    assert load_crops("summer")["basil"].water_by_week[3] > winter["lettuce"].water_by_week[3]


def test_soil_loss_matches_fao_winter_crops():
    """Daily moisture loss implied by the FAO crop data stays close to the simulation's
    normal (6 %) and hot-day (9 %) loss values."""
    from src.farm.models import load_crops
    from src.farm.simulation import BASE_LOSS, HOT_LOSS, GAIN_PER_LITRE
    for crop in load_crops("winter").values():
        if crop.name == "fallow" or "winter" not in crop.seasons:
            continue
        for weekly in crop.water_by_week:
            daily_loss = weekly / 7 * GAIN_PER_LITRE
            assert BASE_LOSS - 0.5 <= daily_loss <= HOT_LOSS
