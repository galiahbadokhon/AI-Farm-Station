"""Integration tests covering cross-module data flow and simulation invariants."""
from src.agent.agent import FarmAgent
from src.farm.models import Action, FarmerInput, Reading
from src.farm.simulation import FarmSim, Scenario, run


def test_impossible_budget_fallow_uses_zero_water():
    farmer = FarmerInput(
        season="winter",
        wanted_crops=["lettuce", "spinach"],
        weekly_budget_l=1.0,
        last_season={1: "pak choi", 2: "radish"},
    )
    agent = FarmAgent(farmer)
    assert agent.plan.crop == {1: "fallow", 2: "fallow"}
    result = run(Scenario(name="impossible budget", weekly_budget_l=1.0), agent)
    assert result["water_used_l"] == 0.0
    assert result["in_range_pct"] is None
    assert result["planted_zones"] == 0


def test_budget_cut_visible_same_morning():
    sc = Scenario(name="cut", weekly_budget_l=7.0, budget_cut={"day": 4, "new_budget": 4.0})
    sim = FarmSim(sc)
    for _ in range(3):
        sim.read()
        sim.step(Action(water_l={1: 0.5, 2: 0.5}))  # 3.0 L used across days 1-3
    r4 = sim.read()
    assert r4.day == 4
    # New weekly budget is 4.0 L and 3.0 L were already used -> 1.0 L left on morning 4
    assert sim.budget_left == 1.0


def test_daylog_reported_matches_reading_seen_by_agent():
    sc = Scenario(name="normal", seed=7)
    sim = FarmSim(sc)
    for _ in range(sc.days):
        seen = sim.read()
        entry = sim.step(Action(water_l={1: 0.25, 2: 0.25}))
        assert entry.reported == seen.moisture


def test_agent_never_requests_more_than_tank_or_budget():
    farmer = FarmerInput(
        season="winter",
        wanted_crops=["lettuce", "spinach"],
        weekly_budget_l=4.0,
        last_season={1: "pak choi", 2: "radish"},
    )
    agent = FarmAgent(farmer)
    sim = FarmSim(
        Scenario(
            name="tight fault",
            weekly_budget_l=4.0,
            fault={"zone": 1, "type": "missing", "from_day": 1},
            budget_cut={"day": 4, "new_budget": 2.0},
            seed=3,
        )
    )
    for _ in range(7):
        reading = sim.read()
        limit = min(sim.tank, sim.budget_left)
        action = agent(reading, {"budget_left": sim.budget_left, "days_left": 7 - sim.day + 1})
        assert sum(action.water_l.values()) <= limit + 1e-9
        sim.step(action)


def test_agent_explanations_include_budget_and_fallow():
    farmer = FarmerInput(
        season="winter",
        wanted_crops=["lettuce", "spinach"],
        weekly_budget_l=1.0,
        last_season={1: "pak choi", 2: "radish"},
    )
    agent = FarmAgent(farmer)
    reading = Reading(day=1, moisture={1: 50.0, 2: 50.0}, tank_l=10.0)
    action = agent(reading, {"budget_left": 0.0, "days_left": 7})
    assert action.water_l == {1: 0.0, 2: 0.0}
    assert any("BudgetOK" in reason for reason in action.reasons)
    assert any("Planted(" in reason for reason in action.reasons)


def test_day4_symptom_is_not_hardcoded_wilting():
    symptoms = set()
    for seed in range(40):
        sim = FarmSim(Scenario(name="s", seed=seed))
        for _ in range(3):
            sim.read()
            sim.step(Action(water_l={1: 0.25, 2: 0.25}))
        symptoms.add(sim.read().symptom)
    assert len(symptoms) >= 2
