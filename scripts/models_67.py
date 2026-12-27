#!/usr/bin/env python3
"""Fit all 67 frozen watch-time models from a user-wave panel and audit displayed values.

The model formulas, samples and expected printed fields are read from
expected/model_specifications_67.csv. No model selection or threshold tuning occurs here.
Input is a private local panel; output contains aggregate model results only.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm


def transitions(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["user_id", "wave"]).copy()
    assert not p.duplicated(["user_id", "wave"]).any()
    assert p.groupby("user_id").size().eq(3).all()
    w = p.pivot(index="user_id", columns="wave")
    c, k, l = w["comment_count"], w["click_count"], w["like_count"]
    d = pd.DataFrame(index=w.index)
    d["dC"] = c[2] - c[1]
    d["dlC"] = np.log1p(c[2]) - np.log1p(c[1])
    den1, den2 = c[1] + k[1] + l[1], c[2] + k[2] + l[2]
    cross = c[1] * (k[2] + l[2]) - c[2] * (k[1] + l[1])
    d["D_exact"] = (cross > 0).astype(int)
    d["deltaP"] = c[2] / den2 - c[1] / den1
    d["admissible"] = (d.dC > 0) & (den1 > 0) & (den2 > 0)
    d["dS"] = c[2] / den2 - c[1] / den1
    for v in ["total", "mean", "median"]:
        for wave in [2, 3]:
            d[f"{v}{wave}"] = w[f"watch_time_{v}"][wave]
    return d


def fit_one(base: pd.DataFrame, r: pd.Series) -> dict:
    fam = r.sensitivity_family
    historical_original = fam == "historical_original_core"
    d = base.loc[base.dC > 0].copy() if historical_original else base.loc[base.admissible].copy()
    d["D"] = d["dS"].lt(0).fillna(False).astype(int) if historical_original else d["D_exact"]
    if pd.notna(r.margin_pp):
        d["D"] = (d.deltaP < -float(r.margin_pp) / 100).astype(int)
    if fam == "fixed_common_sample":
        d = d.dropna(subset=[f"{v}{wave}" for v in ["total", "mean", "median"] for wave in [2, 3]])
    if fam == "zero_missing_handling" and r.model_id.startswith("DROP_ZERO"):
        d = d[(d.total2 > 0) & (d.total3 > 0)]
    if fam == "zero_missing_handling" and r.model_id.startswith("ZERO_AS0"):
        d[["mean2", "mean3", "median2", "median3"]] = d[["mean2", "mean3", "median2", "median3"]].fillna(0)
    if pd.notna(r.trim_lower_ms):
        d = d[d.total3.between(float(r.trim_lower_ms), float(r.trim_upper_ms), inclusive="both")]

    formula = r.model_formula
    outcome = "total"
    if "mean" in formula or "b_mean" in formula:
        outcome = "mean"
    if "median" in formula or "b_median" in formula:
        outcome = "median"
    scale = 1.0
    if "/ 1000" in r.transformation:
        scale = 1000.0
    elif "/ 3600000" in r.transformation:
        scale = 3600000.0
    raw_linear = r.transformation == "identity/raw linear scale"
    change = fam == "change_score"
    if change:
        d["y"] = d.total3 - d.total2
    else:
        d["y"] = d[f"{outcome}3"] / scale
        if not raw_linear:
            d["y"] = np.log1p(d.y)

    pred = [x for x in str(r.predictors).split(";") if x != "D"]
    for x in pred:
        if x in ["dlC", "dC"]:
            continue
        if x in ["W2raw", "W2mean", "W2median"]:
            v = "total" if x == "W2raw" else x.replace("W2", "")
            d[x] = d[f"{v}2"]
        else:
            v = "total" if x in ["lW2", "b_total"] else ("mean" if "mean" in x else "median")
            d[x] = d[f"{v}2"] / scale
            if not raw_linear or x.startswith("b_") or x.startswith("lW2"):
                d[x] = np.log1p(d[x])
    cols = ["y", "D"] + pred
    d = d[cols].dropna()
    if fam == "standardized_outcome":
        d["y"] = (d.y - d.y.mean()) / d.y.std(ddof=1)
    n_gwkp = int(d.D.sum())
    if raw_linear:
        # Algebraically equivalent centered fit with an intercept. Centering avoids
        # loss of displayed precision for millisecond-scale raw linear models.
        # Keep the frozen formula's predictor-before-D column order and record the
        # event count before centering the binary regressor.
        d["y"] = d.y - d.y.mean()
        d[["D"] + pred] = d[["D"] + pred] - d[["D"] + pred].mean()
    xcols = (pred + ["D"]) if raw_linear else (["D"] + pred)
    X = sm.add_constant(d[xcols], has_constant="add")
    m = sm.OLS(d.y, X).fit(cov_type="HC1")
    ci = m.conf_int().loc["D"]
    return {
        "model_id": r.model_id, "N": len(d), "N_GWKP": n_gwkp,
        "coefficient_D": m.params.D, "robust_SE": m.bse.D,
        "CI_lower": ci.iloc[0], "CI_upper": ci.iloc[1],
        "p_value": m.pvalues.D, "R_squared": m.rsquared,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels-root", required=True)
    ap.add_argument("--expected", default=str(Path(__file__).resolve().parents[1] / "expected/model_specifications_67.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.panels_root)
    specs = pd.read_csv(args.expected)
    panels = {
        "equal7d": root / "02_EQUAL_LENGTH_PANEL/PANELS/kuailive_panel_balanced.csv",
        "historical_unequal_original": root / "01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv",
        "historical_unequal_admissibility_corrected": root / "01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv",
    }
    cache = {key: transitions(pd.read_csv(path)) for key, path in panels.items()}
    actual = pd.DataFrame([fit_one(cache[r.time_specification], r) for _, r in specs.iterrows()])
    expected_cols = ["N", "N_GWKP", "coefficient_D", "robust_SE", "CI_lower", "CI_upper", "p_value", "R_squared"]
    check = specs[["model_id"] + expected_cols].merge(actual, on="model_id", suffixes=("_expected", "_actual"), validate="one_to_one")
    check["N_PASS"] = check.N_expected.eq(check.N_actual)
    check["N_GWKP_PASS"] = check.N_GWKP_expected.eq(check.N_GWKP_actual)
    for c in expected_cols[2:]:
        # Six-decimal publication display tolerance; never uses a scientific-result override.
        check[c + "_PASS"] = (check[c + "_expected"] - check[c + "_actual"]).abs().le(0.0000005000001)
    passcols = [c for c in check if c.endswith("_PASS")]
    check["STATUS"] = np.where(check[passcols].all(axis=1), "PASS", "MISMATCH")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    actual.to_csv(out / "watch_models_67_actual.csv", index=False)
    check.to_csv(out / "watch_models_67_comparison.csv", index=False)
    summary = {"models": len(check), "passed": int(check.STATUS.eq("PASS").sum()), "mismatched": int(check.STATUS.eq("MISMATCH").sum()),
               "numeric_fields_compared": len(check) * 8,
               "mismatches": check.loc[check.STATUS.eq("MISMATCH"), "model_id"].tolist()}
    import json
    (out / "watch_models_67_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["mismatched"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
