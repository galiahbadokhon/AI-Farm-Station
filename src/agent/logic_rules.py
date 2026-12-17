"""Two-zone Horn rules. Inputs are trusted moisture estimates in percent."""
from math import inf
from functools import lru_cache

ZONES = (1, 2)


def _zone_rules(z):
    def atom(name):
        return f"{name}({z})"

    rules = [(atom('MoistureKnown'), (atom(source),))
             for source in ('ReadingTrusted', 'EstimateUsed', 'Predicted')]
    rules.extend([
        (atom('Allowed'), ('TankOK', 'BudgetOK', atom('Planted'),
                           atom('NotWet'), atom('MoistureKnown'))),
        (atom('AllowedHalf'), (atom('Allowed'), 'TankHalfOK', 'BudgetHalfOK',
                               atom('Confident'))),
        (atom('SafeDose'), (atom('Allowed'), atom('Uncertain'))),
        (atom('Alert'), (atom('Uncertain'),)),
        (atom('Alert'), (atom('SensorFault'),)),
        (atom('Alert'), (atom('Conflict'),))
    ])
    for shortage in ('TankLow', 'BudgetLow'):
        rules.append((atom('Conflict'), (atom('Dry'), atom('Planted'), shortage)))
    return rules


RULES = tuple(_zone_rules(1) + _zone_rules(2) +
              [('AlertWater', ('TankLow',)), ('AlertWater', ('BudgetLow',))])


def validate_rules():
    return all(isinstance(head, str) and head and body and
               all(isinstance(x, str) and x for x in body) for head, body in RULES)


def planted(crop_plan, z):
    return crop_plan is None or str(crop_plan.crop.get(z)).lower() not in ('fallow', 'none', '')


def observe(moisture_estimate, tank_l, budget_left=inf, crop_plan=None,
            belief=None, predicted=False):
    facts = set()
    for name, value in [('Tank', tank_l), ('Budget', budget_left)]:
        facts.add(name + ('OK' if value >= .25 else 'Low'))
        if value >= .5:
            facts.add(name + 'HalfOK')
    for z in ZONES:
        def add(name):
            facts.add(f'{name}({z})')
        add('Planted' if planted(crop_plan, z) else 'Fallow')
        add('Uncertain' if belief and belief.unsure.get(z) else 'Confident')
        fault = belief and belief.fault_prob.get(z, 0) > .5
        if fault:
            add('SensorFault')
        value = moisture_estimate.get(z)
        if value is None or not 0 <= value <= 100:
            add('Alert')
            continue
        add('Predicted' if predicted else 'EstimateUsed' if fault else 'ReadingTrusted')
        add('Wet' if value > 60 else 'NotWet')
        if value < 40:
            add('Dry')
    return facts


@lru_cache(maxsize=512)
def _closure(base):
    known = set(base)
    while True:
        before = len(known)
        for head, body in RULES:
            if known.issuperset(body):
                known.add(head)
        if len(known) == before:
            return frozenset(known)


def forward_chain(facts):
    return _closure(frozenset(facts))


def backward_chain(goal, facts, path=frozenset()):
    if goal in facts:
        return True
    if goal in path:
        return False
    return any(all(backward_chain(x, facts, path | {goal}) for x in body)
               for head, body in RULES if head == goal)


def decide_permissions(moisture_estimate, tank_l, budget_left=inf, crop_plan=None,
                       belief=None, predicted=False):
    facts = forward_chain(observe(moisture_estimate, tank_l, budget_left,
                                  crop_plan, belief, predicted))
    options = {}
    for z in ZONES:
        if f'SafeDose({z})' in facts:
            options[z] = (.25,)
        elif f'AllowedHalf({z})' in facts:
            options[z] = (0., .25, .5)
        elif f'Allowed({z})' in facts:
            options[z] = (0., .25)
        else:
            options[z] = (0.,)
    return options


def allowed_zones(moisture_estimate, tank_l, budget_left=inf, crop_plan=None, belief=None):
    options = decide_permissions(moisture_estimate, tank_l, budget_left, crop_plan, belief)
    return {z: max(options[z]) > 0 for z in ZONES}


def explain(zone, moisture_estimate, tank_l, budget_left=inf, crop_plan=None, belief=None):
    facts = observe(moisture_estimate, tank_l, budget_left, crop_plan, belief)
    goal = f'Allowed({zone})'
    if backward_chain(goal, facts):
        return f'Zone {zone} allowed: crop present, moisture known and at most 60%, resources available.'
    body = next(body for head, body in RULES if head == goal)
    missing = [x for x in body if not backward_chain(x, facts)]
    return f"Zone {zone} blocked. Missing conditions: {', '.join(missing)}."
