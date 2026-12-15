"""CSP crop planner (Chapter 6).                                    Owner: Bayan

Variables: crop and planting week (1-4) for each zone.
Domains:   crops allowed in the season (lettuce, pak choi, spinach, radish, basil, fallow).
Hard:      weekly water need <= budget; crop fits the season.
Soft:      rotation (no same family as last season), farmer preferences (weighted).

TODO (Bayan):
  1. AC-3 to remove impossible values before search
  2. Backtracking with MRV, LCV and forward checking
  3. Count nodes expanded (for the report)
  4. If no full plan: drop the lowest-weight soft rule, list it in relaxed_rules
  5. Min-conflicts repair after a budget cut
  6. Baselines: plain backtracking, greedy "preferred crop first"

PLACEHOLDER below: gives each zone the farmer's first wanted crop in season,
or fallow. Replace it with the real solver; keep the same function signature.
"""
from src.farm.models import ZONES, CropPlan, FarmerInput, load_crops


def plan_crops(farmer: FarmerInput, crops=None) -> CropPlan:
    crops = crops or load_crops(farmer.season)
    in_season = [c for c in farmer.wanted_crops if c in crops and farmer.season in crops[c].seasons]
    choice = {}
    for i, z in enumerate(ZONES):
        choice[z] = in_season[i % len(in_season)] if in_season else "fallow"
    return CropPlan(crop=choice, planting_week={z: 1 for z in ZONES},
                    relaxed_rules=["PLACEHOLDER: real CSP not built yet"])
