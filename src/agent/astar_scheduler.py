"""Rolling irrigation search. Internal units: tenths of a point and quarter litres."""
from dataclasses import dataclass
from heapq import heappush, heappop
from itertools import count, product
from math import floor, isfinite

from .logic_rules import ZONES, planted, decide_permissions, observe, forward_chain, explain


def units(litres):
    if not isfinite(litres) or litres < 0:
        raise ValueError('Supply finite nonnegative water amounts.')
    return floor(litres * 4)


def lift_units(m):
    return max(0, (400 - m + 49) // 50)


@dataclass(frozen=True)
class State:
    step: int
    levels: tuple
    budget: int
    tank: int


@dataclass
class Plan:
    schedule: list
    cost_l: float
    strict: bool
    expanded: int


@dataclass
class TodayDecision:
    water_l: dict
    schedule: list
    reasons: list
    alerts: list


class WateringProblem:
    def __init__(self, moisture_estimate, allowed, budget_left, tank_l, days_left,
                 crop_plan=None, belief=None, next_week_budget_l=None, loss=9):
        if days_left not in range(1, 8) or not 0 <= loss <= 100:
            raise ValueError('Expected 1–7 remaining days and a nonnegative loss up to 100.')
        self.days_left = days_left
        self.next_week_units = units(next_week_budget_l or 0)
        self.crop_plan = crop_plan
        self.active = tuple(planted(crop_plan, z) for z in ZONES)
        self.loss = round(loss * 10)
        levels = []
        for z in ZONES:
            value = moisture_estimate.get(z)
            if planted(crop_plan, z) and (value is None or not 0 <= value <= 100):
                raise ValueError(f'Provide a valid Bayesian estimate for zone {z}.')
            levels.append(round((value or 0) * 10))
        self.start = State(0, tuple(levels), units(budget_left), units(tank_l))
        doses = decide_permissions(moisture_estimate, tank_l, budget_left, crop_plan, belief)
        self.today = {z: doses[z] if allowed.get(z, False) else (0.,) for z in ZONES}
        self.shortage = sum(min(v) for v in self.today.values()) > min(tank_l, budget_left)
        if self.shortage:
            # If two safe doses compete for one unit, give it to the drier zone.
            priority = min((z for z in ZONES if min(self.today[z]) > 0),
                           key=lambda z: moisture_estimate[z])
            self.today = {z: (.25,) if z == priority else (0.,) for z in ZONES}

    def actions(self, s):
        choices = self.today
        if s.step:
            moisture = {z: m / 10 for z, m in zip(ZONES, s.levels)}
            choices = decide_permissions(moisture, s.tank / 4, s.budget / 4,
                                         self.crop_plan, predicted=True)
        for pair in product(*(choices[z] for z in ZONES)):
            action = tuple(int(x * 4) for x in pair)
            if sum(action) <= min(s.budget, s.tank):
                yield action

    def result(self, s, action):
        levels = tuple(max(0, min(1000, m - self.loss + 50 * dose))
                       for m, dose in zip(s.levels, action))
        budget = s.budget - sum(action)
        if s.step + 1 == self.days_left:
            budget = self.next_week_units
        return State(s.step + 1, levels, budget, s.tank - sum(action))

    def outside(self, s):
        return sum(active and not 400 <= m <= 600
                   for active, m in zip(self.active, s.levels))

    def h(self, s, strict):
        # Under a relaxed goal, staying dry may cost less than full recovery.
        cap = 4 * (7 - s.step)
        needs = [lift_units(m) for active, m in zip(self.active, s.levels) if active]
        return sum(needs) if strict else sum(min(n, cap) for n in needs)


def best_first_search(problem, strict=True, method='astar'):
    if method not in ('astar', 'ucs'):
        raise ValueError('Use astar or ucs.')
    serial = count()
    start = problem.start
    queue = [(0, next(serial), 0, start)]
    best = {start: 0}
    parent = {}
    expanded = 0
    while queue:
        _, _, cost, state = heappop(queue)
        if best[state] != cost:
            continue
        if state.step == 7:
            if strict and problem.outside(state):
                continue
            path = []
            while state != start:
                state, pair = parent[state]
                path.append({z: q / 4 for z, q in zip(ZONES, pair)})
            return Plan(path[::-1], cost / 4, strict, expanded)
        expanded += 1
        for pair in problem.actions(state):
            child = problem.result(state, pair)
            g = cost + sum(pair) + 4 * problem.outside(child)
            if g >= best.get(child, float('inf')):
                continue
            best[child] = g
            parent[child] = (state, pair)
            h = problem.h(child, strict) if method == 'astar' else 0
            heappush(queue, (g + h, next(serial), g, child))
    return Plan([], float('inf'), strict, expanded)


def plan_week(moisture_estimate, allowed, budget_left, tank_l, days_left,
              crop_plan=None, belief=None, next_week_budget_l=None, loss=9, method='astar'):
    problem = WateringProblem(moisture_estimate, allowed, budget_left, tank_l,
                              days_left, crop_plan, belief, next_week_budget_l, loss)
    plan = best_first_search(problem, True, method)
    if plan.schedule:
        return plan
    fallback = best_first_search(problem, False, method)
    fallback.expanded += plan.expanded
    return fallback


def plan_watering(moisture_estimate, allowed, budget_left, tank_l, days_left, **options):
    """Team starter interface. Only the first action is executed."""
    return plan_week(moisture_estimate, allowed, budget_left, tank_l,
                     days_left, **options).schedule[0]


def decide_today(reading, info, crop_plan=None, belief=None, next_week_budget_l=None):
    """Optional integrated entry point receiving the team's Reading and BeliefResult."""
    moisture = dict(reading.moisture)
    if belief:
        for z in ZONES:
            if moisture.get(z) is None or belief.fault_prob[z] > .5:
                moisture[z] = belief.moisture_estimate.get(z)
    args = (moisture, reading.tank_l, info['budget_left'], crop_plan, belief)
    facts = forward_chain(observe(*args))
    alerts = sorted(x for x in facts if x.startswith('Alert'))
    reasons = [explain(z, *args) for z in ZONES]
    if any(planted(crop_plan,z) and f'MoistureKnown({z})' not in facts for z in ZONES):
        return TodayDecision({z: 0. for z in ZONES}, [], reasons,
                             alerts + ['Missing usable estimate. Check readings before watering.'])
    allowed = {z: f'Allowed({z})' in facts for z in ZONES}
    plan = plan_week(moisture, allowed, info['budget_left'], reading.tank_l,
                     info['days_left'], crop_plan, belief, next_week_budget_l)
    if not plan.strict:
        alerts.append('Day-seven target infeasible. Using minimum-cost fallback.')
    for z in ZONES:
        if f'SafeDose({z})' in facts and not plan.schedule[0][z]:
            alerts.append(f'Insufficient water for safe dose in zone {z}.')
    return TodayDecision(plan.schedule[0], plan.schedule, reasons, alerts)
