"""All experiments for the sensor checker and the whole agent.        Owner: Ghala

Usage:  python -m experiments.run_experiments      (from the project folder)
Output: experiments/outputs/*.csv and a summary on the screen

A. Fault detection   Report 1, objective 2: 10 cases per fault type and 30 clean readings.
                     Repeated with 500 and 1500 cases, because 10 cases can be lucky.
B. Symptom ranking   Report 1, objective 2: 15 cases, true cause in the top two.
C. Whole agent       Report 3: 8 scenarios x 10 seeds, against the baselines and an oracle
                     that sees the true soil moisture. Repeated with 100 seeds, because
                     results from 10 seeds still change a lot.
                     Every run also has a random symptom cause on day 4 (Report 3).
D. Stuck sensors     Why the simple check keeps zones in range as often as the network.
Run it again whenever a teammate's module changes: part C depends on all modules.
"""
import csv
import math
import random
import time
from pathlib import Path

import src.agent.agent as agent_module
from src.agent.agent import FarmAgent
from src.agent.astar_scheduler import plan_watering
from src.agent.bayes_net import CAUSES, check_readings, rank_causes, simple_check
from src.agent.csp_planner import plan_crops
from src.agent.logic_rules import allowed_zones
from src.farm.baselines import threshold_policy, timer_policy
from src.farm.models import (DOSES, TARGET_HIGH, TARGET_LOW, ZONES, Action, BeliefResult,
                             FarmerInput, moisture_level)
from src.farm.simulation import FAULT_TYPES, FarmSim, Scenario

RESULTS = Path(__file__).resolve().parent / "outputs"
CHECKERS = {"bayes_net": check_readings, "simple_check": simple_check}


# ---------------------------------------------------------------- A. fault detection
def fault_case(fault_type, seed):
    """Four mornings with random watering; is the sensor of zone 1 faulty on morning 4?
    Faults start on day 2, 3 or 4. A stuck sensor starts on day 2 or 3, because its first
    stuck value is still the correct one, so there is nothing to detect on that day."""
    rng = random.Random(f"{fault_type}-{seed}")
    fault = None
    if fault_type != "clean":
        start = rng.choice([2, 3] if fault_type == "stuck" else [2, 3, 4])
        fault = {"zone": 1, "type": fault_type, "from_day": start}
    sim = FarmSim(Scenario(days=4, fault=fault, seed=seed, weekly_budget_l=99,
                           start_moisture={z: rng.uniform(TARGET_LOW, TARGET_HIGH) for z in ZONES},
                           hot_days=tuple(d for d in range(1, 5) if rng.random() < 0.3)))
    history, last = [], {z: 0.0 for z in ZONES}
    for _ in range(3):
        reading = sim.read()
        for check in CHECKERS.values():                  # both see the same four mornings
            check(reading, history, last)
        history.append(reading)
        last = {z: rng.choice(DOSES) for z in ZONES}
        sim.step(Action(water_l=last))
    reading, truth = sim.read(), sim.moisture[1]
    return {name: check(reading, history, last) for name, check in CHECKERS.items()}, truth


def run_fault_detection():
    rows = []
    for size, faulty_n, clean_n in [("report1", 10, 30), ("large", 500, 1500)]:
        for kind in FAULT_TYPES + ("clean",):
            n = clean_n if kind == "clean" else faulty_n
            flagged, error = {c: 0 for c in CHECKERS}, {c: 0.0 for c in CHECKERS}
            for seed in range(n):
                results, truth = fault_case(kind, seed)
                for name, r in results.items():
                    flagged[name] += r.fault_prob[1] > 0.5
                    error[name] += abs(r.moisture_estimate[1] - truth)
            for name in CHECKERS:
                rows.append({"size": size, "type": kind, "checker": name, "cases": n,
                             "flagged": flagged[name], "flagged_pct": round(100 * flagged[name] / n, 1),
                             "mean_moisture_error": round(error[name] / n, 2)})
    return rows


# ---------------------------------------------------------------- B. symptom ranking
# (moisture zone 1, moisture zone 2, symptom, true cause). Written by hand before running the
# network, and not changed afterwards. Symptoms follow common extension-service descriptions.
SYMPTOM_CASES = [
    (30, 50, "wilting", "water_stress"), (28, 33, "wilting", "water_stress"),
    (36, 48, "wilting", "water_stress"), (33, 52, "yellowing", "water_stress"),
    (78, 75, "yellowing", "water_stress"),
    (50, 52, "leaf_spots", "disease"), (66, 64, "leaf_spots", "disease"),
    (55, 47, "wilting", "disease"), (48, 51, "yellowing", "disease"),
    (35, 50, "leaf_spots", "disease"),
    (50, 50, "yellowing", "nutrient_lack"), (45, 56, "yellowing", "nutrient_lack"),
    (58, 53, "leaf_spots", "nutrient_lack"), (34, 47, "yellowing", "nutrient_lack"),
    (51, 49, "wilting", "nutrient_lack"),
]


def run_symptoms():
    rows = []
    for i, (m1, m2, symptom, truth) in enumerate(SYMPTOM_CASES, 1):
        levels = [0.0] * 5
        for m in (m1, m2):
            levels[moisture_level(m)] += 0.5
        ranked = rank_causes(symptom, levels)
        order = [cause for cause, _ in ranked]
        rows.append({"case": i, "moisture_1": m1, "moisture_2": m2, "symptom": symptom, "true_cause": truth,
                     **{f"p_{c}": dict(ranked)[c] for c in CAUSES},
                     "rank_of_truth": order.index(truth) + 1})
    return rows


# ---------------------------------------------------------------- C. whole agent
def scenarios(seed):
    """The 8 scenarios of Report 3. The seed changes the start moisture, the sensor noise,
    the faulty zone and the first day of the fault. All policies get the same ones."""
    rng = random.Random(seed)
    start = {z: rng.uniform(42, 58) for z in ZONES}
    zone, day = rng.choice(ZONES), rng.choice([2, 3])

    def make(name, budget=7.0, fault=None, cut=None):
        return Scenario(name=name, weekly_budget_l=budget, start_moisture=dict(start), seed=seed, budget_cut=cut,
                        fault=fault and {"zone": zone, "type": fault, "from_day": day})
    cut = {"day": 4, "new_budget": 4.0}
    return [make("normal"), make("30% budget cut", budget=4.9), make("impossible budget", budget=1.0),
            make("mid-week budget cut", cut=cut), make("stuck sensor", fault="stuck"),
            make("noisy sensor", fault="noisy"), make("missing readings", fault="missing"),
            make("stuck + budget cut", fault="stuck", cut=cut)]


SYMPTOM_DAY = 4


def run_week(sc, policy_name):
    sim = FarmSim(sc)
    farmer = FarmerInput(season="winter", wanted_crops=["lettuce", "spinach"],
                         weekly_budget_l=sc.weekly_budget_l, last_season={1: "pak choi", 2: "radish"})
    crop_plan = plan_crops(farmer)
    rank, frozen, cause, symptom = "", "", "", ""

    def oracle(reading, history, last_watering):
        return BeliefResult(fault_prob={z: 0.0 for z in ZONES}, moisture_estimate=dict(sim.moisture),
                            unsure={z: False for z in ZONES})

    checker = {**CHECKERS, "oracle": oracle}.get(policy_name)
    if checker:
        policy = FarmAgent(farmer)
        if policy_name == "bayes_net":                   # keep the result to check the ranking
            def checker(reading, history, last_watering):
                nonlocal rank, cause, symptom
                result = check_readings(reading, history, last_watering)
                if sim.day == SYMPTOM_DAY:
                    cause = sim.symptom_cause
                    symptom = reading.symptom or ""
                    rank = [c for c, _ in result.ranked_causes].index(cause) + 1
                return result
    else:
        policy = {"timer": timer_policy, "threshold": threshold_policy}[policy_name]

    original, wrong = agent_module.check_readings, 0
    try:
        if checker:
            agent_module.check_readings = checker        # same agent, different sensor checker
        for _ in range(sc.days):
            reading = sim.read()                         # applies day's budget_cut and symptom
            if sc.fault and sc.fault["type"] == "stuck" and sim.day == sc.fault["from_day"]:
                frozen = reading.moisture[sc.fault["zone"]]
            info = {"budget_left": sim.budget_left, "days_left": sc.days - sim.day + 1,
                    "next_week_budget_l": sc.weekly_budget_l}
            # What the exact same logic + A* scheduler does if it knows the true moisture:
            oracle_belief = BeliefResult(fault_prob={z: 0.0 for z in ZONES},
                                         moisture_estimate=dict(sim.moisture),
                                         unsure={z: False for z in ZONES})
            oracle_allowed = allowed_zones(dict(sim.moisture), reading.tank_l,
                                           budget_left=info["budget_left"],
                                           crop_plan=crop_plan, belief=oracle_belief)
            best = plan_watering(dict(sim.moisture), oracle_allowed,
                                 info["budget_left"], reading.tank_l, info["days_left"],
                                 crop_plan=crop_plan, belief=oracle_belief,
                                 next_week_budget_l=sc.weekly_budget_l)
            action = policy(reading, info)
            wrong += sum(action.water_l[z] != best[z] for z in ZONES)
            sim.step(action)
    finally:
        agent_module.check_readings = original
    active = [z for z in ZONES if str(crop_plan.crop.get(z, "")).lower() not in ("fallow", "none", "")]
    zone_days_all = sc.days * len(ZONES)
    in_range_all_pct = 100 * sum(sum(d.in_range.values()) for d in sim.log) / zone_days_all
    if active:
        in_range_pct = 100 * sum(sum(d.in_range[z] for z in active) for d in sim.log) / (sc.days * len(active))
    else:
        in_range_pct = ""
    return {"water_l": sum(sum(d.watered.values()) for d in sim.log),
            "in_range_pct": in_range_pct,
            "in_range_all_pct": in_range_all_pct,
            "planted_zones": len(active),
            "wrong_action_pct": 100 * wrong / zone_days_all,
            "stuck_value": frozen, "true_cause": cause or sim.symptom_cause,
            "symptom": symptom or (sim.symptom_shown or ""), "rank_of_truth": rank}


POLICIES = ("timer", "threshold", "simple_check", "bayes_net", "oracle")


def run_agent(seeds):
    rows = []
    for seed in range(seeds):
        for sc in scenarios(seed):
            for policy in POLICIES:
                r = run_week(sc, policy)
                rows.append({"scenario": sc.name, "seed": seed, "policy": policy,
                             **{k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}})
    return rows


def _mean_sd(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return "", ""
    mean = sum(nums) / len(nums)
    var = sum((x - mean) ** 2 for x in nums) / len(nums)
    return round(mean, 2), round(math.sqrt(var), 2)


def average(rows, seeds):
    rows, out = [r for r in rows if r["seed"] < seeds], []
    for name in dict.fromkeys(r["scenario"] for r in rows):
        for policy in POLICIES:
            group = [r for r in rows if r["scenario"] == name and r["policy"] == policy]
            w_m, w_sd = _mean_sd([r["water_l"] for r in group])
            ir_m, ir_sd = _mean_sd([r["in_range_pct"] for r in group])
            ia_m, ia_sd = _mean_sd([r["in_range_all_pct"] for r in group])
            wa_m, wa_sd = _mean_sd([r["wrong_action_pct"] for r in group])
            out.append({
                "scenario": name, "policy": policy, "seeds": len(group),
                "water_l": w_m, "water_sd": w_sd,
                "in_range_pct": ir_m, "in_range_sd": ir_sd,
                "in_range_all_pct": ia_m, "in_range_all_sd": ia_sd,
                "wrong_action_pct": wa_m, "wrong_action_sd": wa_sd,
            })
    return out


def weekly_symptoms(rows):
    """Top-1 and top-2 accuracy of the symptom ranking in the weekly runs."""
    out = []
    for seeds in (10, 100):
        ranks = [r["rank_of_truth"] for r in rows if r["policy"] == "bayes_net" and r["seed"] < seeds and r["rank_of_truth"] != ""]
        out.append({"seeds": seeds, "runs": len(ranks),
                    "top1_pct": round(100 * sum(k == 1 for k in ranks) / len(ranks), 1),
                    "top2_pct": round(100 * sum(k <= 2 for k in ranks) / len(ranks), 1)})
    return out


# ---------------------------------------------------------------- D. stuck sensors
def stuck_analysis(rows):
    """Compare Bayesian network and simple check split by the frozen sensor value."""
    table = {(r["scenario"], r["seed"], r["policy"]): r for r in rows}
    out = []
    for name in ("stuck sensor", "stuck + budget cut"):
        for group, test in (("below 45", lambda v: v < 45), ("45 or more", lambda v: v >= 45),
                            ("all", lambda v: True)):
            pairs = [(table[name, s, "bayes_net"], table[name, s, "simple_check"])
                     for s in range(100) if test(table[name, s, "bayes_net"]["stuck_value"])]
            bn, simple = (sum(p[i]["in_range_pct"] for p in pairs) / len(pairs) for i in (0, 1))
            out.append({"scenario": name, "stuck_value": group, "weeks": len(pairs),
                        "bayes_net_in_range": round(bn, 1), "simple_check_in_range": round(simple, 1)})
    return out


# ---------------------------------------------------------------- output
def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def show(title, rows):
    print(f"\n{title}")
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) + 2 for k in rows[0]}
    print("".join(k.ljust(w) for k, w in widths.items()))
    for r in rows:
        print("".join(str(r[k]).ljust(w) for k, w in widths.items()))


if __name__ == "__main__":
    t0 = time.perf_counter()
    faults, symptoms, runs = run_fault_detection(), run_symptoms(), run_agent(100)
    summary = average(runs, 10) + average(runs, 100)
    save("fault_detection.csv", faults)
    save("symptom_ranking.csv", symptoms)
    save("agent_runs.csv", runs)
    save("agent_summary.csv", summary)
    save("symptom_weekly.csv", weekly_symptoms(runs))
    save("stuck_analysis.csv", stuck_analysis(runs))
    show("A. Fault detection (flagged: want high for faults, low for clean)", faults)
    show("B. Symptom ranking", symptoms)
    top = [sum(r["rank_of_truth"] <= k for r in symptoms) for k in (1, 2)]
    print(f"True cause first: {top[0]}/{len(symptoms)}, in the top two: {top[1]}/{len(symptoms)}"
          f" (guessing gives 1/3 and 2/3)")
    show("C. Whole agent, mean ± SD of 10 seeds and of 100 seeds", summary)
    show("C. Symptom ranking in the weekly runs", weekly_symptoms(runs))
    show("D. Stuck sensors, planted zone-days in range (%), 100 seeds", stuck_analysis(runs))
    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s")
