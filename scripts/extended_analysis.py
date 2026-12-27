#!/usr/bin/env python3
"""Independent integer-cross-product audit for CL/CLK/CLKG and frozen panel outputs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd


def calculate(path):
    d = pd.read_csv(path).sort_values(["user_id", "wave"])
    assert not d.duplicated(["user_id", "wave"]).any() and d.groupby("user_id").size().eq(3).all()
    v = d[["comment_count", "like_count", "click_count", "gift_count"]].to_numpy(dtype="int64").reshape(-1, 3, 4)
    x, y = v[:, :-1, :].reshape(-1, 4), v[:, 1:, :].reshape(-1, 4)
    dc = y[:, 0] - x[:, 0]; growth = dc > 0
    users = np.repeat(d.user_id.unique(), 2); wave = np.tile([1, 2], len(v))
    states, cross, dens = [], [], []
    for k in (2, 3, 4):
        a, b = x[:, :k].sum(1), y[:, :k].sum(1)
        defined = (a > 0) & (b > 0)
        n = y[:, 0] * a - x[:, 0] * b
        states.append(np.where(~defined, -1, np.where(growth & (n < 0), 1, 0)))
        cross.append(n); dens.append(a * b)
    cl, clk, clkg = states
    admiss = growth & (clk >= 0); common = growth & (cl >= 0) & (clk >= 0); gifts = admiss & (clkg >= 0)
    matrix = lambda s, t, m: [[int(np.sum(m & (s == i) & (t == j))) for j in (0, 1)] for i in (0, 1)]
    gw = clk == 1; delta = y - x
    res = {"users": len(v), "rows": len(d), "transitions": len(x), "growth": int(growth.sum()),
           "CLK_eligible": int(admiss.sum()), "undefined_growth": int((growth & (clk < 0)).sum()),
           "GWKP": int(gw.sum()), "ties": int((admiss & (cross[1] == 0)).sum()),
           "positive_share": int((admiss & (cross[1] > 0)).sum()), "common": int(common.sum()),
           "matrix": matrix(cl, clk, common), "gift_matrix": matrix(clk, clkg, gifts),
           "CLKG_own_n": int((growth & (clkg >= 0)).sum()), "CLKG_GWKP": int((clkg == 1).sum()),
           "contributing_users": len(np.unique(users[admiss])), "common_users": len(np.unique(users[common]))}
    res["waves"] = [{"wave": k, "growth": int((growth & (wave == k)).sum()),
                     "admiss": int((admiss & (wave == k)).sum()), "gwkp": int((gw & (wave == k)).sum()),
                     "exits": int((common & (cl == 1) & (clk == 0) & (wave == k)).sum()),
                     "zero_like_exits": int((common & (cl == 1) & (clk == 0) & (wave == k) & (x[:, 1] == 0)).sum())} for k in (1, 2)]
    res["thresholds"] = [[[int((m & (cross[1] * 100 < -q * dens[1])).sum()), int(m.sum())] for q in (0, 1, 2)]
                         for m in [admiss & (dc >= i) for i in (1, 2, 3)]]
    res["components"] = {"click_up": int((gw & (delta[:, 2] > 0)).sum()), "like_up": int((gw & (delta[:, 1] > 0)).sum()),
                         "both": int((gw & (delta[:, 2] > 0) & (delta[:, 1] > 0)).sum()),
                         "combined_gt_C": int((gw & (delta[:, 1] + delta[:, 2] > dc)).sum()),
                         "mean_delta": delta[gw].mean(0).tolist(), "ratio": float(delta[gw, 2].sum() / delta[gw, 1:3].sum())}
    res["description"] = {col: {"mean": float(d[col].mean()), "sd": float(d[col].std()), "median": float(d[col].median()),
                                "q1": float(d[col].quantile(.25)), "q3": float(d[col].quantile(.75)), "max": int(d[col].max())}
                          for col in ["comment_count", "click_count", "like_count", "gift_count"]}
    # Zero-configuration audit on the CL/CLK common-defined universe.
    z = pd.DataFrame({"C_a": x[:, 0], "L_a": x[:, 1], "K_a": x[:, 2], "C_b": y[:, 0], "L_b": y[:, 1], "K_b": y[:, 2],
                      "CL": cl, "CLK": clk, "common": common})
    u = z[z.common].copy()
    pos = (u[["C_a", "C_b", "L_a", "L_b", "K_a", "K_b"]] > 0).all(axis=1)
    zero = u[~pos].copy()
    zero["configuration"] = zero[["C_a", "L_a", "K_a", "L_b", "K_b"]].eq(0).apply(
        lambda r: "+".join(c for c in ["C_a", "L_a", "K_a", "L_b", "K_b"] if r[c]), axis=1)
    zrows = []
    for cfg, sub in zero.groupby("configuration"):
        entry = int(((sub.CL == 0) & (sub.CLK == 1)).sum()); exit_ = int(((sub.CL == 1) & (sub.CLK == 0)).sum())
        zrows.append({"configuration": cfg, "N": len(sub), "Entry": entry, "Exit": exit_, "Non_switch": len(sub) - entry - exit_})
    ztab = pd.DataFrame(zrows).sort_values("N", ascending=False)
    return res, pd.DataFrame({"user_id": users, "wave": wave, "state": clk}), ztab


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--panels-root", required=True); ap.add_argument("--expected", required=True); ap.add_argument("--out", required=True)
    args = ap.parse_args(); root = Path(args.panels_root); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    eq, a, z_eq = calculate(root / "02_EQUAL_LENGTH_PANEL/PANELS/kuailive_panel_balanced.csv")
    hi, b, z_hi = calculate(root / "01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv")
    m = b.merge(a, on=["user_id", "wave"], suffixes=("_hist", "_eq"))
    temporal = pd.crosstab(m.state_hist, m.state_eq).reindex(index=[0, 1, -1], columns=[0, 1, -1], fill_value=0)
    actual = {"equal": eq, "historical": hi, "nominal_matched": len(m), "matched_users": m.user_id.nunique(), "temporal_matrix": temporal.values.tolist()}
    expected = json.loads(Path(args.expected).read_text())
    target = {k: expected[k] for k in actual}
    mismatches = []
    def compare(a, b, path=""):
        if isinstance(b, dict):
            for k in b:
                if k not in a: mismatches.append(path + "/" + k + " missing")
                else: compare(a[k], b[k], path + "/" + k)
        elif isinstance(b, list):
            if a != b: mismatches.append(path + " list differs")
        elif isinstance(b, (int, float)):
            if not np.isclose(a, b, rtol=1e-10, atol=1e-10): mismatches.append(f"{path}: actual={a} expected={b}")
        elif a != b: mismatches.append(path)
    compare(actual, target)
    (out / "extended_panel_actual.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")
    z_eq.to_csv(out / "equal7d_zero_configuration.csv", index=False); z_hi.to_csv(out / "historical_zero_configuration.csv", index=False)
    temporal.to_csv(out / "temporal_three_state_independent.csv")
    report = {"status": "PASS" if not mismatches else "MISMATCH", "mismatches": mismatches}
    (out / "extended_panel_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if mismatches: raise SystemExit(2)

if __name__ == "__main__": main()
