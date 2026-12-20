# AI Farm Station

**CS3081 Artificial Intelligence, Effat College of Engineering, Fall 2026**  
**Instructor:** Dr. Naila Marir  
**Group:** 6, Section: 1  
**Main chapter:** Chapter 6 (Constraint Satisfaction Problems)  
**Supporting chapters:** Chapter 2, Chapters 3–4, Chapters 8–9, Chapters 13–14  
**Textbook:** S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson, 2020.

## Links

- **GitHub:** https://github.com/galiahbadokhon/AI-Farm-Station
- **Video (5 minutes maximum):** https://youtu.be/u8Y7cSXyupo
- **Website:** https://galiahbadokhon.github.io/AI-Farm-Station/

## About the project

Small farms must plan crops and water them within a limited weekly budget while crop rules conflict and soil sensors fail. AI Farm Station integrates four classical AI techniques behind one shared weekly water budget:

1. **CSP crop planner** (`src/agent/csp_planner.py`, Ch. 6) — AC-3, backtracking with MRV/LCV/forward checking, and min-conflicts repair for seasonal budget drops.
2. **Dynamic Bayesian network** (`src/agent/bayes_net.py`, Ch. 13–14) — exact variable elimination over 50 two-point moisture bins to detect stuck, out-of-range, missing and noisy readings, plus a symptom-ranking network.
3. **Propositional Horn logic rules** (`src/agent/logic_rules.py`, Ch. 8–9) — forward chaining to permit doses within tank/budget/fallow/safety limits, and backward chaining to explain every decision.
4. **A* watering scheduler** (`src/agent/astar_scheduler.py`, Ch. 3–4) — 7-day rolling optimal plan with an admissible heuristic and relaxed-goal fallback.

### What is new in this design
- One weekly water budget shared end-to-end across CSP planning, logic rules, and A* scheduling.
- A 50-bin dynamic Bayesian network that catches stuck sensors repeating identical readings inside a single moisture band.
- Leaving zones fallow as an explicit, explained answer when water cannot sustain crops (`0.0 L` watered under a 1 L budget).
- Backward-chaining explanations tied directly to the live budget, crop plan, and sensor fault state.

## Folder structure

```
AI-Farm-Station/
├── README.md
├── requirements.txt
├── run_demo.py                 # Single-week demo + saved 100-seed averages
├── data/crops.json             # FAO-56 crop coefficients, seasons, families
├── src/farm/                   # models, simulation, timer/threshold baselines
├── src/agent/                  # CSP, Bayesian net, logic rules, A*, FarmAgent
├── tests/                      # 55 unit & integration tests
├── experiments/                # run_experiments, run_astar_experiments, run_csp_experiments, make_charts
│   └── outputs/                # All CSVs and PNG/PDF charts
├── slides/                     # 2_Slides.pptx, 3_Poster.pptx 
└── docs/                       # index.html, figures/, report/ (LaTeX source), Reports 1–3 PDFs
```

## How to install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/galiahbadokhon/AI-Farm-Station.git
cd AI-Farm-Station
pip install -r requirements.txt
```

## How to run the demo

```bash
python run_demo.py
```

You should see: the crop plan chosen by the CSP, then one simulated week (seed 0) for three scenarios (normal, stuck sensor, budget cut) with the water used and the share of days in the 40–60% moisture range for the timer, the threshold rule and our agent, followed by the 100-seed averages used in the report, slides and poster.

Other commands:

```bash
python -m pytest tests                       # 55 unit & integration tests (< 1 s)
python -m experiments.run_csp_experiments    # CSP vs plain vs greedy (< 1 s)
python -m experiments.run_astar_experiments  # A* vs UCS, 5,600 decisions (~4 min)
python -m experiments.run_experiments        # full suite, 100 seeds (~15 min)
python -m experiments.make_charts            # regenerate PNG/PDF charts
```

## Key Results (simulation, 100 seeds per scenario)

- **Normal week:** Agent used **4.38 ± 0.31 L** vs **7.00 L** for the daily timer (**37.4% less water**) and kept planted zones in 40–60% moisture on **97.8 ± 3.5%** of zone-days (timer: 42.3 ± 17.3%).
- **Sensor faults (planted zone-days in range):**
  - Stuck sensor: **94.4 ± 5.4%** vs **72.6 ± 10.5%** (simple check)
  - Missing readings: **96.1 ± 4.9%** vs **68.2 ± 10.3%** (simple check)
  - Noisy sensor: **90.4 ± 10.4%** vs **71.7 ± 13.1%** (simple check)
- **Impossible budget (1.0 L):** CSP leaves both zones fallow and the agent uses **0.00 L** (correct behavior).
- **Mid-week budget cuts:** **86.6 ± 11.1%** (cut only) and **86.1 ± 11.2%** (stuck + cut) — slightly below the 90% target; even the oracle reaches **89.8 ± 10.3%**, showing the water limit itself is binding.
- **CSP planner (20 cases):** 0 hard-rule violations, **1,574** vs **5,016** nodes (69% fewer than plain backtracking), mean **0.43 ms** (max 1.47 ms).
- **A* vs UCS (5,600 decisions):** Equal cost on 5,600/5,600 decisions; **25.8% fewer nodes overall** (**40.2%** on strict decisions). Relaxed goal used in **16.7%** of decisions. **0** wet-soil doses and **0** over-limit requests.
- **Fault detection (500/fault, 1,500 clean):** 96.0% stuck, 100% out-of-range, 100% missing, 71.8% noisy, **0.5% false alarms**.
- **Symptom ranking:** 14/15 (**93.3%**) top-2 on hand-written cases; **85.8%** top-2 (**58.9%** top-1) across 800 weekly runs with independent, moisture-correlated symptoms.

## Libraries

- Python standard library only for the agent and simulation
- `pytest` (tests)
- `matplotlib` (charts)

## Team

| Name | Student ID | Role |
|---|---|---|
| Galiah Badokhon | S24109427 | Farm simulation, agent loop, timer and threshold baselines, architecture figure, website |
| Bayan Abduldaym | S24109196 | Crop data, CSP crop planner, 20 test cases, plain backtracking and greedy baselines |
| Remas Rawas | S24109161 | Logic safety rules, A* watering scheduler, uniform-cost search baseline, slides and demo |
| Ghala Bin Salim | S24109159 | Bayesian network, simple-check baseline, full experiments and charts, slides and poster, GitHub integration |
