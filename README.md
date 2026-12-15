# AI Farm Station — CS3081 Final Project

**Course:** CS3081 Artificial Intelligence, Fall 2026
**Team:** Galiah, Bayan, Remas, Ghala
**Instructor:** Dr. Naila Marir
**Main chapter:** Chapter 6 (Constraint Satisfaction Problems)
**Supporting chapters:** Chapter 2, Chapters 3–4, Chapters 8–9, Chapters 13–14
**Textbook:** Artificial Intelligence: A Modern Approach (4th Edition), Russell and Norvig

## Project description
AI Farm Station is a small smart farm with two planting zones, soil moisture sensors, a water tank, a filter, a pump and two valves. The farmer enters the season, the crops they want, last season's crops and the weekly water budget. The agent plans crops, checks sensor readings for faults, decides which zones may be watered and plans the week's watering with the least water. All results come from simulation.

## Adversarial challenges
1. Conflicting rules: the water budget, crop choices, seasons and crop rotation cannot always be satisfied together.
2. Noisy observations: a soil sensor can give a stuck, out-of-range, missing or noisy reading.
3. Incomplete knowledge: a plant symptom can have more than one cause.

## AI techniques
| Module | Chapter | File | Owner |
| --- | --- | --- | --- |
| CSP crop planner | 6 | `src/agent/csp_planner.py` | Bayan |
| Bayesian network sensor checker | 13–14 | `src/agent/bayes_net.py` | Ghala |
| Logic safety rules | 8–9 | `src/agent/logic_rules.py` | Remas |
| A* watering scheduler | 3–4 | `src/agent/astar_scheduler.py` | Remas |
| Agent and simulation | 2 | `src/agent/agent.py`, `src/farm/` | Galiah |

## Folder structure
```
AI-Farm-Station/
├── README.md
├── requirements.txt
├── run_demo.py           run one week and compare with the baselines
├── data/crops.json       crop water needs, seasons, families
├── src/farm/             models (shared formats), simulation, baselines
├── src/agent/            the AI modules and the agent that connects them
├── tests/                automatic tests
├── experiments/          experiment scripts and results
└── docs/                 reports, poster, slides
```

## Installation
Requires Python 3.10 or newer.
```bash
git clone https://github.com/galiahbadokhon/AI-Farm-Station.git
cd AI-Farm-Station
pip install -r requirements.txt
```

## Usage
Run the demo:
```bash
python run_demo.py
```
Run the tests:
```bash
python -m pytest tests
```

## Dependencies
- Python 3.10+ (standard library only for the agent and simulation)
- pytest (for the tests)

## Team roles
1. Galiah: simulation, agent, baselines, website (Chapter 2)
2. Bayan: CSP crop planner, poster (Chapter 6)
3. Remas: logic rules, A* scheduler, slides and demo (Chapters 3–4, 8–9)
4. Ghala: Bayesian network, experiments, GitHub submission (Chapters 13–14)

## References
S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2020.
