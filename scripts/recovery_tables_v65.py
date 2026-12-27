#!/usr/bin/env python3
"""Recompute V6.5 Tables S28-S30 from real panels and frozen bootstrap draws.

No manuscript value is used to calculate an output. Frozen expected CSV files are
used only by validate.py for independent, cell-level comparison.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def transitions(path):
    d = pd.read_csv(path).sort_values(["user_id", "wave"])
    assert not d.duplicated(["user_id", "wave"]).any()
    assert d.groupby("user_id").size().eq(3).all()
    cols = ["comment_count", "like_count", "click_count", "gift_count"]
    v = d[cols].to_numpy(dtype="int64").reshape(-1, 3, 4)
    x, y = v[:, :-1, :].reshape(-1, 4), v[:, 1:, :].reshape(-1, 4)
    wave = np.tile([1, 2], len(v))
    growth = y[:, 0] > x[:, 0]
    states = {}
    for name, k in [("CL", 2), ("CLK", 3), ("CLKG", 4)]:
        a, b = x[:, :k].sum(1), y[:, :k].sum(1)
        defined = (a > 0) & (b > 0)
        cross = y[:, 0] * a - x[:, 0] * b
        states[name] = np.where(~defined, -1, np.where(growth & (cross < 0), 1, 0))
    return x, y, wave, growth, states


def s28_row(label, w, wave, growth, states):
    m = growth & (wave == w)
    return {"Specification": label, "Transition": f"{w}->{w+1}", **{
        name: f"{int((m & (states[name] == 1)).sum())}/{int((m & (states[name] >= 0)).sum())}"
        for name in ["CL", "CLK", "CLKG"]}}


def configuration_rows(label, x, y, growth, states):
    cl, clk = states["CL"], states["CLK"]
    common = growth & (cl >= 0) & (clk >= 0)
    six = np.column_stack([x[:, 0], x[:, 1], x[:, 2], y[:, 0], y[:, 1], y[:, 2]])
    all_positive = (six > 0).all(axis=1)
    masks = [all_positive, ~all_positive,
             (x[:, 1] == 0) & (np.delete(six, 1, axis=1) > 0).all(axis=1)]
    names = ["All six counts positive", "At least one zero",
             "Zero baseline likes; all other counts positive"]
    rows = []
    for name, mask in zip(names, masks):
        m = common & mask
        vals = [int((m & (cl == 0) & (clk == 0)).sum()),
                int((m & (cl == 0) & (clk == 1)).sum()),
                int((m & (cl == 1) & (clk == 0)).sum()),
                int((m & (cl == 1) & (clk == 1)).sum())]
        rows.append({"Specification": label, "Configuration": name, "N": int(m.sum()),
                     "Stay non-GWKP": vals[0], "Enter GWKP": vals[1],
                     "Exit GWKP": vals[2], "Stay GWKP": vals[3]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.panels_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "Equal seven-day": root / "02_EQUAL_LENGTH_PANEL/PANELS/kuailive_panel_balanced.csv",
        "Historical": root / "01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv"
    }
    s28, s29 = [], []
    for label, path in paths.items():
        x, y, wave, growth, states = transitions(path)
        for w in [1, 2]:
            s28.append(s28_row(label, w, wave, growth, states))
        s29.extend(configuration_rows(label, x, y, growth, states))
    s28df, s29df = pd.DataFrame(s28), pd.DataFrame(s29)
    s28df.to_csv(out / "S28_wave_reference_prevalence.csv", index=False)
    s29df.to_csv(out / "S29_zero_configuration_reclassification.csv", index=False)

    results = json.loads((out / "results.json").read_text())
    h = results["historical"]
    draws = pd.read_csv(out / "historical_common_bootstrap.csv")
    primary = pd.read_csv(out / "historical_primary_bootstrap.csv")
    specs = [
        ("CLK own-domain prevalence", h["gwkp"], h["admissible"], "prevalence", primary),
        ("CL common-domain prevalence", h["CL_gwkp"], h["common"], "CL", draws),
        ("CLK common-domain prevalence", h["CLK_common_gwkp"], h["common"], "CLK", draws),
        ("CL minus CLK", h["CL_gwkp"] - h["CLK_common_gwkp"], h["common"], "gap", draws),
        ("Gross switching", h["switches"], h["common"], "switch", draws),
    ]
    s30 = []
    for metric, num, den, col, frame in specs:
        lo, hi = np.quantile(frame[col].to_numpy(), [.025, .975])
        unit = "pp" if metric == "CL minus CLK" else "%"
        s30.append({"Metric": metric, "Numerator": int(num), "Denominator": int(den),
                    "Estimate": num / den, "CI_lower": float(lo), "CI_upper": float(hi),
                    "Display": f"{num:,}/{den:,} = {100*num/den:.2f}{unit}; 95% CI [{100*lo:.2f}, {100*hi:.2f}] {unit}"})
    pd.DataFrame(s30).to_csv(out / "S30_historical_bootstrap_summary.csv", index=False)
    print(json.dumps({"S28_rows": len(s28df), "S29_rows": len(s29df), "S30_rows": len(s30)}, indent=2))


if __name__ == "__main__":
    main()
