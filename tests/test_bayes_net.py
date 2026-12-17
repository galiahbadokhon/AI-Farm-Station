"""Tests for the Bayesian network.  Owner: Ghala"""
from itertools import product

import pytest

from src.agent.bayes_net import (
    BINS, STATES, Factor, check_readings, cpt_fault, cpt_moisture, cpt_reading, cpt_same,
    cpt_symptom, first_belief, make_cpt, rank_causes, simple_check, update, variable_elimination,
    water_delivered)
from src.farm.models import Reading


def week(values, water=0.0, checker=check_readings):
    """Feed zone 1 a list of readings; zone 2 stays healthy. Returns the last result."""
    history, last, tank, zone2 = [], {1: 0.0, 2: 0.0}, 10.0, 60.0
    for day, value in enumerate(values, 1):
        r = Reading(day=day, moisture={1: value, 2: zone2}, tank_l=tank)
        result = checker(r, history, last)
        history.append(r)
        last = {1: water, 2: 0.0}
        tank -= water
        zone2 -= 6.1
    return result


def test_textbook_burglary_network():
    """AIMA section 13.3: P(Burglary | JohnCalls, MaryCalls) = 0.284."""
    T, F = True, False
    alarm = {(T, T): .95, (T, F): .94, (F, T): .29, (F, F): .001}
    factors = [
        Factor(("B",), {(T,): .001, (F,): .999}),
        Factor(("E",), {(T,): .002, (F,): .998}),
        Factor(("B", "E", "A"), {(b, e, a): (p if a else 1 - p) for (b, e), p in alarm.items() for a in (T, F)}),
        Factor(("A", "J"), {(T, T): .90, (T, F): .10, (F, T): .05, (F, F): .95}),
        Factor(("A", "M"), {(T, T): .70, (T, F): .30, (F, T): .01, (F, F): .99}),
    ]
    answer = variable_elimination(("B",), {"J": T, "M": T}, factors, ["E", "A"])
    assert answer.table[(T,)] == pytest.approx(0.284, abs=0.001)


@pytest.mark.parametrize("factor, parents", [
    (cpt_moisture(0.0), 1), (cpt_moisture(0.25), 1), (cpt_moisture(0.5), 1), (cpt_fault(), 1),
    (cpt_reading(), 2), (cpt_reading(25), 2), (cpt_same(), 1), (cpt_symptom(), 3), (first_belief(), 0)])
def test_every_cpt_row_adds_up_to_one(factor, parents):
    totals = {}
    for k, p in factor.table.items():
        totals[k[:parents]] = totals.get(k[:parents], 0) + p
    assert all(t == pytest.approx(1) for t in totals.values())


def test_elimination_matches_full_enumeration():
    """One sensor update, compared with adding up every combination by hand."""
    start = update(None, 0.0, 50.0, None)
    got = update(start, 0.25, 50.0, 50.0)
    move, fault, read, same = cpt_moisture(0.25).table, cpt_fault().table, cpt_reading(25).table, cpt_same().table
    full = {}
    for prev, pf, true, f in product(BINS, STATES, BINS, STATES):
        p = (start.table.get((prev, pf), 0) * move.get((prev, true), 0) * fault.get((pf, f), 0)
             * read.get((true, f, 25), 0) * same[(f, "yes")])
        full[(true, f)] = full.get((true, f), 0) + p
    total = sum(full.values())
    for k, p in full.items():
        assert got.table.get(k, 0) == pytest.approx(p / total, abs=1e-12)


def test_healthy_sensor_is_trusted():
    r = week([55.0, 48.8, 43.1, 34.0])
    assert r.fault_prob[1] < 0.5 and r.moisture_estimate[1] == 34.0


def test_stuck_sensor_is_found_and_replaced():
    r = week([60.0, 54.0, 54.0, 54.0])
    assert r.fault_prob[1] > 0.5
    assert 36 < r.moisture_estimate[1] < 45        # truth is 42 on normal days


@pytest.mark.parametrize("bad", [None, -5.0, 130.0])
def test_missing_and_out_of_range(bad):
    r = week([60.0, 54.0, bad])
    assert r.fault_prob[1] > 0.5 and 43 < r.moisture_estimate[1] < 50


def test_noisy_jump_is_found():
    assert week([55.0, 49.0, 75.0]).fault_prob[1] > 0.5


def test_bad_first_reading_does_not_crash():
    r = week([None])
    assert r.unsure[1] and 0 <= r.moisture_estimate[1] <= 100


def test_unfinished_watering_is_read_from_the_tank():
    """The agent asked for 0.5 L but the tank only dropped 0.2 L."""
    before = Reading(day=1, moisture={1: 50.0, 2: 50.0}, tank_l=0.2)
    now = Reading(day=2, moisture={1: 48.0, 2: 44.0}, tank_l=0.0)
    assert water_delivered({1: 0.5, 2: 0.5}, before, now) == {1: 0.2, 2: 0.0}


def test_refilled_tank():
    """The tank went from 2 L to 10 L overnight: the 0.5 L was still delivered."""
    before = Reading(day=1, moisture={1: 50.0, 2: 50.0}, tank_l=2.0)
    now = Reading(day=2, moisture={1: 54.0, 2: 44.0}, tank_l=10.0)
    assert water_delivered({1: 0.5, 2: 0.0}, before, now) == {1: 0.5, 2: 0.0}


def test_stuck_sensor_with_rounding_jitter():
    """49.99 and 50.01 are the same stuck value, although they fall in different bins."""
    assert week([56.0, 50.01, 49.99, 50.01]).fault_prob[1] > 0.9
    assert week([56.0, 50.01, 49.99], checker=simple_check).fault_prob[1] == 1.0


def test_wrong_cpt_is_rejected():
    with pytest.raises(ValueError):
        make_cpt(("A", "B"), {("a", "x"): 0.5, ("a", "y"): 0.4}, parents=1)


def test_symptoms():
    very_dry, ok = [1, 0, 0, 0, 0], [0, 0, 1, 0, 0]
    assert rank_causes("wilting", very_dry)[0][0] == "water_stress"
    assert rank_causes("leaf_spots", ok)[0][0] == "disease"
    assert rank_causes("yellowing", ok)[0][0] == "nutrient_lack"
    assert rank_causes(None, ok) == []
    assert len(rank_causes("unknown word", ok)) == 3


def test_simple_baseline():
    assert week([60.0, 54.0, 54.0], checker=simple_check).fault_prob[1] == 1.0
    assert week([60.0, 54.0, None], checker=simple_check).moisture_estimate[1] == 54.0
    assert week([55.0, 49.0, 75.0], checker=simple_check).fault_prob[1] == 0.0   # misses noise
