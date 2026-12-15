"""From the repository root run: python3 -m experiments.remas_demo_week"""
from src.agent.logic_rules import allowed_zones, explain
from src.agent.astar_scheduler import plan_week


def main():
    moisture = {1: 45., 2: 64.}
    budget, tank = 7., 6.5
    allowed = allowed_zones(moisture, tank, budget)
    for zone in moisture:
        print(explain(zone, moisture, tank, budget))
    plans = []
    for method in ('astar', 'ucs'):
        plan = plan_week(moisture, allowed, budget, tank, 7, method=method)
        plans.append(plan)
        print(method.upper(), 'cost:', plan.cost_l, 'expanded:', plan.expanded)
    assert plans[0].cost_l == plans[1].cost_l
    print('Day     Z1 L    Z2 L    Z1 end    Z2 end    Tank L')
    for day, pair in enumerate(plans[0].schedule, 1):
        tank -= sum(pair.values())
        for zone in moisture:
            moisture[zone] = max(0, moisture[zone] - 9 + 20 * pair[zone])
        print(f'{day:3} {pair[1]:8.2f}{pair[2]:8.2f}{moisture[1]:9.1f}%'
              f'{moisture[2]:9.1f}%{tank:10.2f}')
    print('This is a forecast. Apply day 1 and replan tomorrow with new readings.')


if __name__ == '__main__':
    main()
