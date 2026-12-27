#!/usr/bin/env python3
"""Export machine-readable aggregate tables corresponding to V6.5 computational tables."""
import argparse, json
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--outputs", required=True)
    args = ap.parse_args(); out = Path(args.outputs); tab = out / "tables"; tab.mkdir(parents=True, exist_ok=True)
    results = json.loads((out / "results.json").read_text())
    panel = json.loads((out / "extended_panel_actual.json").read_text())
    rows = []
    for spec in ["equal7d", "historical"]:
        r = results[spec]; p = panel["equal" if spec == "equal7d" else "historical"]
        rows += [
            {"Specification": spec, "Quantity": "Balanced users", "Value": r["users"]},
            {"Specification": spec, "Quantity": "User-wave records", "Value": r["records"]},
            {"Specification": spec, "Quantity": "Adjacent transitions", "Value": r["transitions"]},
            {"Specification": spec, "Quantity": "Comment-growth transitions", "Value": r["growth"]},
            {"Specification": spec, "Quantity": "CLK-admissible", "Value": r["admissible"]},
            {"Specification": spec, "Quantity": "GWKP", "Value": r["gwkp"]},
            {"Specification": spec, "Quantity": "Common-defined", "Value": r["common"]},
            {"Specification": spec, "Quantity": "CL GWKP on common", "Value": r["CL_gwkp"]},
            {"Specification": spec, "Quantity": "CLK GWKP on common", "Value": r["CLK_common_gwkp"]},
            {"Specification": spec, "Quantity": "Reclassified", "Value": r["switches"]},
            {"Specification": spec, "Quantity": "Reclassification rate", "Value": r["switches"] / r["common"]},
            {"Specification": spec, "Quantity": "GWKP prevalence", "Value": r["gwkp"] / r["admissible"]},
            {"Specification": spec, "Quantity": "Click fraction of net surrounding increment", "Value": r["component"]["click_fraction_net_increment"]},
        ]
    pd.DataFrame(rows).to_csv(tab / "Table2_and_S20_primary_accounting.csv", index=False)
    for spec, key in [("equal7d", "equal"), ("historical", "historical")]:
        p = panel[key]
        pd.DataFrame(p["description"]).T.reset_index(names="Event").to_csv(tab / f"{spec}_S3_descriptive_statistics.csv", index=False)
        pd.DataFrame([{"direction": d, "count": n} for d, n in [("Negative", p["GWKP"]), ("Zero", p["ties"]), ("Positive", p["positive_share"])]]).to_csv(tab / f"{spec}_S4_directional_classification.csv", index=False)
        pd.DataFrame(p["matrix"], index=["CL Non-GWKP", "CL GWKP"], columns=["CLK Non-GWKP", "CLK GWKP"]).to_csv(tab / f"{spec}_S9_common_matrix.csv")
        pd.DataFrame(p["gift_matrix"], index=["CLK Non-GWKP", "CLK GWKP"], columns=["CLKG Non-GWKP", "CLKG GWKP"]).to_csv(tab / f"{spec}_S10_CLK_CLKG_matrix.csv")
        pd.DataFrame([p["components"]]).to_csv(tab / f"{spec}_S6_component_summary.csv", index=False)
        pd.DataFrame(p["waves"]).to_csv(tab / f"{spec}_wave_accounting.csv", index=False)
        pd.DataFrame([{"min_comment_growth": i+1, "margin": margin, "GWKP": val[0], "eligible": val[1], "rate": val[0]/val[1]}
                      for i, grid in enumerate(p["thresholds"]) for margin, val in zip([0, .01, .02], grid)]).to_csv(tab / f"{spec}_S5_S27_threshold_grid.csv", index=False)
    pd.DataFrame(panel["temporal_matrix"], index=["Historical Non-GWKP", "Historical GWKP", "Historical Undefined"], columns=["Equal Non-GWKP", "Equal GWKP", "Equal Undefined"]).to_csv(tab / "S11_temporal_three_state.csv")
    for spec in ["equal7d", "historical"]:
        pd.read_csv(out / f"{spec}_zero_configuration.csv").to_csv(tab / f"{spec}_S7_zero_configurations.csv", index=False)
        pd.read_csv(out / f"{spec}_reference_matrix.csv").to_csv(tab / f"{spec}_reference_matrix_recompute.csv", index=False)
        for label in ["primary", "common"]:
            draws = pd.read_csv(out / f"{spec}_{label}_bootstrap.csv")
            draws.quantile([.025, .5, .975]).T.reset_index(names="Statistic").to_csv(tab / f"{spec}_{label}_bootstrap_intervals.csv", index=False)
    for name in ["S28_wave_reference_prevalence.csv", "S29_zero_configuration_reclassification.csv", "S30_historical_bootstrap_summary.csv"]:
        pd.read_csv(out / name).to_csv(tab / name, index=False)
    models = pd.read_csv(out / "watch_models_67_actual.csv")
    models.to_csv(tab / "S13_S18_all_67_models.csv", index=False)
    groups = {
        "S13": ["EQ7D_M1", "EQ7D_M2", "EQ7D_M3", "EQ7D_M4", "EQ7D_M5"],
        "S14": [f"COMMON_M{i}" for i in range(1, 6)],
        "S15": [f"{u}_M{i}" for u in ["UNIT_MS", "UNIT_SECONDS", "UNIT_HOURS", "RAW_LINEAR", "STD_Y"] for i in range(1, 6)] + [f"DROP_ZERO_TOTAL_M{i}" for i in range(1, 4)] + ["ZERO_AS0_M4", "ZERO_AS0_M5"],
        "S16": None,
        "S17": [f"HIST_ORIG_M{i}" for i in range(1, 6)],
        "S18": [f"HIST_CORR_M{i}" for i in range(1, 6)],
    }
    assigned = set(groups["S13"] + groups["S14"] + groups["S15"] + groups["S17"] + groups["S18"])
    groups["S16"] = [m for m in models.model_id if m not in assigned]
    for name, ids in groups.items(): models[models.model_id.isin(ids)].to_csv(tab / f"{name}_models.csv", index=False)
    print("Exported aggregate computational tables to", tab)

if __name__ == "__main__": main()
