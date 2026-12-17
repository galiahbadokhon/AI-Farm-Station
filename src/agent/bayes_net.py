"""Bayesian network sensor checker (Chapters 13-14).                  Owner: Ghala

Question answered every morning, for each zone:
    "Can I trust this soil sensor, and how wet is the soil really?"
And when a plant looks ill:
    "Which causes are most likely?"

SENSOR NETWORK (one per zone, one slice per morning)

    PrevMoisture, Watering                -> TrueMoisture
    PrevFault                             -> SensorFault
    TrueMoisture, SensorFault, PrevReading -> Reading
    SensorFault, PrevReading, Reading     -> SameAsBefore

SYMPTOM NETWORK

    TrueMoisture                          -> WaterStress
    WaterStress, Disease, NutrientLack    -> Symptom

Two details were added to the Report 3 design:
  * TrueMoisture uses 50 bins of 2 points inside the network, then they are summed into
    the 5 levels. The "ok" level alone is 20 points wide, but soil only loses 6-9 points a
    day, so with 5 levels a stuck sensor could look normal for days.
  * PrevFault, PrevReading and SameAsBefore: a broken sensor usually stays broken, and a
    stuck sensor repeats exactly yesterday's number.

Exact inference by variable elimination (AIMA 4th ed., section 13.3).
All probabilities are hand-set, not learned from data.

Decisions (Report 3):
  P(fault) > 0.5        -> use the network's moisture estimate instead of the reading
  top level prob < 0.6  -> unsure: the agent gives a minimum safe dose and alerts the farmer
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import erf, sqrt
from typing import Iterable, Optional

from src.farm.models import LEVELS, ZONES, BeliefResult, Reading, moisture_level
from src.farm.simulation import BASE_LOSS, GAIN_PER_LITRE, HOT_LOSS

FAULT_LIMIT = 0.5          # above this, stop trusting the reading
SURE_LIMIT = 0.6           # below this, the estimate is "unsure"
SAME_TOLERANCE = 0.05      # readings this close count as identical

BIN = 2                                    # width of one moisture bin (points)
BINS = tuple(range(100 // BIN))            # bin 0 = 0-2%, bin 1 = 2-4%, ... bin 49 = 98-100%
STATES = ("ok", "stuck", "out_of_range", "missing", "noisy")     # values of SensorFault


# ----------------------------------------------------------------------------
# 1. Factors and variable elimination
# ----------------------------------------------------------------------------
class Factor:
    """A table of numbers over some variables. Zero entries are left out to save time."""

    def __init__(self, variables: Iterable[str], table: dict[tuple, float]) -> None:
        self.vars = tuple(variables)
        self.table = {k: p for k, p in table.items() if p > 0}

    def restrict(self, evidence: dict[str, object]) -> Factor:
        """Keep only the rows that agree with the evidence, and drop those variables."""
        keep = [i for i, v in enumerate(self.vars) if v not in evidence]
        fixed = [(i, evidence[v]) for i, v in enumerate(self.vars) if v in evidence]
        table = {tuple(k[i] for i in keep): p for k, p in self.table.items()
                 if all(k[i] == value for i, value in fixed)}
        return Factor([self.vars[i] for i in keep], table)

    def multiply(self, other: Factor) -> Factor:
        """Pointwise product: join rows that agree on the shared variables."""
        shared = [v for v in self.vars if v in other.vars]
        extra = [v for v in other.vars if v not in self.vars]
        mine = [self.vars.index(v) for v in shared]
        theirs = [other.vars.index(v) for v in shared]
        rest = [other.vars.index(v) for v in extra]
        rows = {}
        for k, p in other.table.items():
            rows.setdefault(tuple(k[i] for i in theirs), []).append((tuple(k[i] for i in rest), p))
        table = {}
        for k, p in self.table.items():
            for tail, q in rows.get(tuple(k[i] for i in mine), ()):
                table[k + tail] = p * q
        return Factor(self.vars + tuple(extra), table)

    def sum_out(self, variable: str) -> Factor:
        """Remove a variable by adding up its rows."""
        i = self.vars.index(variable)
        table = {}
        for k, p in self.table.items():
            short = k[:i] + k[i + 1:]
            table[short] = table.get(short, 0.0) + p
        return Factor(self.vars[:i] + self.vars[i + 1:], table)

    def normalise(self) -> Factor:
        total = sum(self.table.values())
        if total == 0:
            raise ValueError("The evidence has probability zero in this network.")
        return Factor(self.vars, {k: p / total for k, p in self.table.items()})


def variable_elimination(query: tuple[str, ...], evidence: dict[str, object],
                         factors: list[Factor], order: list[str]) -> Factor:
    """Return P(query | evidence). `order` lists the hidden variables to eliminate."""
    factors = [f.restrict(evidence) for f in factors]
    for hidden in order:
        related = [f for f in factors if hidden in f.vars]
        if not related:
            continue
        factors = [f for f in factors if hidden not in f.vars]
        combined = related[0]
        for f in related[1:]:
            combined = combined.multiply(f)
        factors.append(combined.sum_out(hidden))
    result = factors[0]
    for f in factors[1:]:
        result = result.multiply(f)
    if set(result.vars) != set(query):
        raise ValueError(f"Expected {query}, got {result.vars}: check the elimination order.")
    columns = [result.vars.index(v) for v in query]
    return Factor(query, {tuple(k[i] for i in columns): p for k, p in result.table.items()}).normalise()


def make_cpt(variables: Iterable[str], table: dict[tuple, float], parents: int) -> Factor:
    """Build a CPT and check that every row adds up to 1. The parents come first in the key."""
    totals = {}
    for k, p in table.items():
        if p < 0:
            raise ValueError(f"Negative probability at {k}.")
        totals[k[:parents]] = totals.get(k[:parents], 0.0) + p
    for row, total in totals.items():
        if abs(total - 1) > 1e-9:
            raise ValueError(f"CPT {tuple(variables)}: row {row} adds up to {total}, not 1.")
    return Factor(variables, table)


# ----------------------------------------------------------------------------
# 2. Probability tables of the sensor network
# ----------------------------------------------------------------------------
P_NEW_FAULT = 0.05         # chance that a working sensor breaks on a given day
P_REPAIRED = 0.05          # chance that a broken sensor works again the next day
P_LOSS = {BASE_LOSS: 0.7, HOT_LOSS: 0.3}   # normal or hot day; the agent is not told which
OK_SD = 1.2                # working sensor: about 1 point of noise, plus the bin width
NOISY_SD = 12.0            # noisy sensor

# P(Reading is a number / missing / outside 0-100 | SensorFault)
P_KIND = {
    #                number  missing  invalid
    "ok":           (0.990,  0.005,   0.005),
    "stuck":        (0.990,  0.005,   0.005),
    "noisy":        (0.990,  0.005,   0.005),
    "missing":      (0.010,  0.985,   0.005),
    "out_of_range": (0.010,  0.005,   0.985),
}
P_STUCK_REPEATS = 0.9      # otherwise it got stuck today, so today's value is still correct
# P(SameAsBefore = yes | SensorFault), when both readings fall in the same bin. The sensor shows
# one decimal, so a 2-point bin holds 20 values: a working sensor repeats one with P = 1/20.
P_SAME = {"ok": 0.05, "stuck": 0.99, "noisy": 0.05, "missing": 0.05, "out_of_range": 0.05}


def to_bin(m: float) -> int:
    return min(int(m // BIN), BINS[-1])


def bin_middle(b: int) -> float:
    return b * BIN + BIN / 2


def first_belief() -> Factor:
    """Before the first reading: any moisture is possible, and the sensor is probably fine."""
    fault = {s: (1 - P_NEW_FAULT if s == "ok" else P_NEW_FAULT / 4) for s in STATES}
    return make_cpt(("TrueMoisture", "SensorFault"),
                    {(b, s): fault[s] / len(BINS) for b in BINS for s in STATES}, parents=0)


@lru_cache(maxsize=None)
def cpt_moisture(litres: float) -> Factor:
    """P(TrueMoisture | PrevMoisture, Watering = litres), from the Report 3 soil model:
    next = previous - loss + litres * gain."""
    table = {}
    for prev in BINS:
        for part in (0.25, 0.75):                       # two points inside the bin
            for loss, p in P_LOSS.items():
                m = (prev + part) * BIN - loss + litres * GAIN_PER_LITRE
                key = (prev, to_bin(min(100.0, max(0.0, m))))
                table[key] = table.get(key, 0.0) + p / 2
    return make_cpt(("PrevMoisture", "TrueMoisture"), table, parents=1)


@lru_cache(maxsize=None)
def cpt_fault() -> Factor:
    """P(SensorFault | PrevFault)"""
    table = {("ok", s): (1 - P_NEW_FAULT if s == "ok" else P_NEW_FAULT / 4) for s in STATES}
    for broken in STATES[1:]:
        for s in STATES:
            table[(broken, s)] = {"ok": P_REPAIRED, broken: 1 - P_REPAIRED}.get(s, 0.0)
    return make_cpt(("PrevFault", "SensorFault"), table, parents=1)


def _bell(middle: float, sd: float) -> list[float]:
    """Probability of each bin under a normal curve, scaled to add up to 1."""
    def cdf(x: float) -> float:
        return 0.5 * (1 + erf((x - middle) / (sd * sqrt(2))))
    p = [cdf((b + 1) * BIN) - cdf(b * BIN) for b in BINS]
    total = sum(p)
    return [x / total for x in p]


@lru_cache(maxsize=None)
def cpt_reading(prev_reading: Optional[int] = None) -> Factor:
    """P(Reading | TrueMoisture, SensorFault, PrevReading = prev_reading).
    Reading is a bin, "missing" or "invalid". prev_reading is a bin, or None if unknown."""
    flat = [1 / len(BINS)] * len(BINS)          # these sensors say nothing about the soil
    table = {}
    for true in BINS:
        ok = _bell(bin_middle(true), OK_SD)
        stuck = ok if prev_reading is None else [
            (1 - P_STUCK_REPEATS) * p + (P_STUCK_REPEATS if b == prev_reading else 0)
            for b, p in zip(BINS, ok)]
        shape = {"ok": ok, "stuck": stuck, "noisy": _bell(bin_middle(true), NOISY_SD),
                 "missing": flat, "out_of_range": flat}
        for s in STATES:
            number, missing, invalid = P_KIND[s]
            for b, p in zip(BINS, shape[s]):
                table[(true, s, b)] = number * p
            table[(true, s, "missing")] = missing
            table[(true, s, "invalid")] = invalid
    return make_cpt(("TrueMoisture", "SensorFault", "Reading"), table, parents=2)


@lru_cache(maxsize=None)
def reading_seen(value: int | str, prev_reading: Optional[int] = None) -> Factor:
    """The table above with today's evidence filled in. Remembered, because building it
    every morning is slow."""
    return cpt_reading(prev_reading).restrict({"Reading": value})


@lru_cache(maxsize=None)
def cpt_same() -> Factor:
    """P(SameAsBefore | SensorFault), used when both readings are in the same bin.
    In different bins the answer is "no" for every sensor state, so it teaches nothing."""
    table = {}
    for s in STATES:
        table[(s, "yes")] = P_SAME[s]
        table[(s, "no")] = 1 - P_SAME[s]
    return make_cpt(("SensorFault", "SameAsBefore"), table, parents=1)


# ----------------------------------------------------------------------------
# 3. One morning of sensor checking
# ----------------------------------------------------------------------------
def is_number(m: Optional[float]) -> bool:
    return m is not None and 0 <= m <= 100


def same_reading(m: Optional[float], before: Optional[float]) -> bool:
    """Same number as yesterday? The small tolerance covers rounding (50.00 and 50.01).
    It must stay below 0.1, the sensor's last decimal."""
    return is_number(m) and is_number(before) and abs(m - before) <= SAME_TOLERANCE


def reading_value(m: Optional[float]) -> int | str:
    """Turn the raw sensor value into a value of the Reading variable."""
    if m is None:
        return "missing"
    return to_bin(m) if is_number(m) else "invalid"


def update(belief: Optional[Factor], litres: float, m: Optional[float], before: Optional[float]) -> Factor:
    """Yesterday's belief + water given + today's reading -> P(TrueMoisture, SensorFault)."""
    same = same_reading(m, before)
    # If it is the same number, use today's bin, so 49.99 and 50.01 do not land in two bins.
    prev_reading = to_bin(m if same else before) if is_number(before) else None
    seen, evidence = reading_seen(reading_value(m), prev_reading), {}
    if belief is None:                                              # first morning
        factors, order = [first_belief(), seen], []
    else:
        yesterday = Factor(("PrevMoisture", "PrevFault"), belief.table)
        factors = [yesterday, cpt_moisture(litres), cpt_fault(), seen]
        order = ["PrevMoisture", "PrevFault"]
        if is_number(m) and to_bin(m) == prev_reading:
            factors.append(cpt_same())
            evidence["SameAsBefore"] = "yes" if same else "no"
    return variable_elimination(("TrueMoisture", "SensorFault"), evidence, factors, order)


def water_delivered(asked: dict, before: Reading, now: Reading) -> dict:
    """Litres each zone really got. If the tank or budget ran out, the tank level shows it.
    The station fills zone 1 first, then zone 2.
    If the tank level went up, it was refilled, so the drop is unknown: trust the request.
    (A small refill that hides only part of the drop cannot be noticed here.)"""
    if now.tank_l > before.tank_l:
        return dict(asked)
    left = max(0.0, before.tank_l - now.tank_l)
    if sum(asked.values()) <= left + 0.011:                         # 0.011 = rounding of tank_l
        return dict(asked)
    given = {}
    for z in ZONES:
        given[z] = round(min(asked.get(z, 0.0), left), 2)
        left -= given[z]
    return given


def fault_probabilities(belief: Factor) -> dict:
    """P(SensorFault) for each state, e.g. {"ok": 0.02, "stuck": 0.95, ...}"""
    p = belief.sum_out("TrueMoisture").table
    return {s: p.get((s,), 0.0) for s in STATES}


def level_probabilities(belief: Factor) -> list[float]:
    """P(TrueMoisture) summed into the 5 levels of Report 3."""
    levels = [0.0] * len(LEVELS)
    for (b,), p in belief.sum_out("SensorFault").table.items():
        levels[moisture_level(bin_middle(b))] += p
    return levels


def expected_moisture(belief: Factor) -> float:
    return sum(bin_middle(b) * p for (b,), p in belief.sum_out("SensorFault").table.items())


# ----------------------------------------------------------------------------
# 4. Symptom network
# ----------------------------------------------------------------------------
CAUSES = ("water_stress", "disease", "nutrient_lack")
SYMPTOMS = ("wilting", "yellowing", "leaf_spots", "none")

P_DISEASE = 0.2
P_NUTRIENT = 0.2
# P(WaterStress = yes | moisture level): very dry, dry, ok, wet, very wet (waterlogged roots)
P_STRESS = (0.90, 0.50, 0.05, 0.15, 0.50)
# What each cause usually looks like:   wilting yellowing leaf_spots none
LOOKS = {
    "water_stress":                     (0.70,  0.15,     0.05,      0.10),
    "disease":                          (0.25,  0.20,     0.45,      0.10),
    "nutrient_lack":                    (0.05,  0.70,     0.15,      0.10),
}
HEALTHY =                               (0.02,  0.02,     0.02,      0.94)


@lru_cache(maxsize=None)
def cpt_symptom() -> Factor:
    """P(Symptom | WaterStress, Disease, NutrientLack). Several causes: average their rows."""
    table = {}
    for active in product((True, False), repeat=3):
        rows = [LOOKS[c] for c, on in zip(CAUSES, active) if on] or [HEALTHY]
        for i, symptom in enumerate(SYMPTOMS):
            table[active + (symptom,)] = sum(r[i] for r in rows) / len(rows)
    return make_cpt(CAUSES + ("Symptom",), table, parents=3)


def rank_causes(symptom: Optional[str], levels: list[float]) -> list[tuple[str, float]]:
    """P(cause | symptom, moisture) for each cause, most likely first.
    These are likely causes, not a diagnosis. They need not add up to 1."""
    if not symptom:
        return []
    factors = [
        Factor(("Level",), {(i,): p for i, p in enumerate(levels)}),
        Factor(("Level", "water_stress"),
               {(i, yes): (p if yes else 1 - p) for i, p in enumerate(P_STRESS) for yes in (True, False)}),
        Factor(("disease",), {(True,): P_DISEASE, (False,): 1 - P_DISEASE}),
        Factor(("nutrient_lack",), {(True,): P_NUTRIENT, (False,): 1 - P_NUTRIENT}),
        cpt_symptom(),
    ]
    evidence = {"Symptom": symptom} if symptom in SYMPTOMS else {}
    ranked = []
    for cause in CAUSES:
        order = ["Level"] + [c for c in CAUSES if c != cause]
        if not evidence:
            order.append("Symptom")             # unknown symptom word: use moisture only
        p = variable_elimination((cause,), evidence, factors, order)
        ranked.append((cause, round(p.table.get((True,), 0.0), 3)))
    return sorted(ranked, key=lambda item: -item[1])


# ----------------------------------------------------------------------------
# 5. The function the agent calls
# ----------------------------------------------------------------------------
def check_readings(reading: Reading, history: list[Reading], last_watering: dict) -> BeliefResult:
    """Check today's readings. `history` holds the earlier mornings, oldest first.

    Today's belief is stored on today's Reading, so tomorrow it becomes PrevMoisture and
    PrevFault. This way every earlier morning still counts, not only the last three.
    """
    yesterday = history[-1] if history else None
    if yesterday is not None and not hasattr(yesterday, "beliefs"):
        raise ValueError("check_readings must be called every morning, starting on day 1.")
    water = water_delivered(last_watering, yesterday, reading) if yesterday else {}

    reading.beliefs = {}
    fault, estimate, unsure, levels = {}, {}, {}, {}
    for z in ZONES:
        if yesterday:
            belief = update(yesterday.beliefs[z], water[z], reading.moisture[z], yesterday.moisture[z])
        else:
            belief = update(None, 0.0, reading.moisture[z], None)
        reading.beliefs[z] = belief
        levels[z] = level_probabilities(belief)
        fault[z] = round(1 - fault_probabilities(belief)["ok"], 3)
        broken = fault[z] > FAULT_LIMIT or not is_number(reading.moisture[z])
        estimate[z] = round(expected_moisture(belief), 1) if broken else reading.moisture[z]
        unsure[z] = broken and max(levels[z]) < SURE_LIMIT

    # The symptom report does not say which zone. With each zone equally likely, the average of
    # both zones is the correct moisture belief. If Reading gets a symptom zone, use levels[zone].
    average = [sum(levels[z][i] for z in ZONES) / len(ZONES) for i in range(len(LEVELS))]
    return BeliefResult(fault_prob=fault, moisture_estimate=estimate, unsure=unsure,
                        ranked_causes=rank_causes(reading.symptom, average))


# ----------------------------------------------------------------------------
# 6. Baseline: range and stuck-value check, no probabilities
# ----------------------------------------------------------------------------
def simple_check(reading: Reading, history: list[Reading], last_watering: dict) -> BeliefResult:
    """Faulty if the value is missing, outside 0-100, or identical to yesterday's.
    Then it uses the last accepted value. It cannot rank symptom causes."""
    fault, estimate, unsure = {}, {}, {}
    for z in ZONES:
        good, before = None, None
        for r in history + [reading]:
            m = r.moisture[z]
            bad = not is_number(m) or same_reading(m, before)
            if not bad:
                good = m
            before = m
        fault[z] = 1.0 if bad else 0.0
        estimate[z] = 50.0 if good is None else good
        unsure[z] = False
    return BeliefResult(fault_prob=fault, moisture_estimate=estimate, unsure=unsure)
