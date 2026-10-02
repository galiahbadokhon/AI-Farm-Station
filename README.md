# AI Farm Station — CS3081 Final Project

**Course:** CS3081 Artificial Intelligence, Fall 2026
**Team:** Galiah, Bayan, Remas, Ghala
**Main chapter:** Chapter 6 (Constraint Satisfaction Problems)
**Supporting chapters:** Chapter 2, Chapters 3–4, Chapters 8–9, Chapters 13–14
**Textbook:** Artificial Intelligence: A Modern Approach (4th Edition), Russell and Norvig

`src/` agent code · `hardware/` sensor, pump and valve code · `data/` crop data and sensor logs · `experiments/` tests and results · `docs/` report, poster and slides

## Project description
AI Farm Station is a small smart farm connected to an app. The prototype has two planting zones with soil moisture sensors, a water tank, a filter, a pump and two valves. The farmer enters the season, the crops they want and the available water. The agent creates a planting plan, schedules watering for each zone, checks for faulty sensor readings and suggests possible causes of plant problems.

## Adversarial challenges
1. Conflicting rules: the water budget, crop choices, growing seasons and crop rotation cannot always be satisfied together.
2. Noisy observations: a soil sensor can give a wrong reading.
3. Incomplete knowledge: a plant symptom can have more than one cause.

## AI techniques
1. Chapter 6, Constraint Satisfaction Problems: the crop plan is solved as a CSP using backtracking, MRV, LCV, forward checking and AC-3. Min-conflicts is used to repair the plan when the water budget changes.
2. Chapters 13–14, Bayesian Networks: used to estimate if a sensor is faulty and to find the most likely cause of a plant problem.
3. Chapters 8–9, Logical Agents: watering rules are written in propositional logic and use forward and backward chaining.
4. Chapters 3–4, Search: A* search is used to build the weekly watering schedule.
5. Chapter 2, Intelligent Agents: the station is designed as an agent that senses, reasons and acts.

## Project objectives
1. Create a planting plan that follows the water budget and farming rules.
2. Explain which rules were relaxed when no full solution exists.
3. Detect faulty sensor readings.
4. Compare water use with a simple timer-based system.

## Team roles
1. Galiah: problem definition, agent design and app (Chapter 2)
2. Bayan: crop data and CSP crop planner (Chapter 6)
3. Remas: hardware, logic rules and A* watering schedule (Chapters 3–4, 8–9)
4. Ghala: Bayesian network and testing (Chapters 13–14)

## Setup
```bash
git clone https://github.com/galiahbadokhon/AI-Farm-Station.git
cd AI-Farm-Station
pip install -r requirements.txt
```
