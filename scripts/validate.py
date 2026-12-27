#!/usr/bin/env python3
"""Validate V6.5 aggregate outputs; expectations are immutable inputs."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--outputs",required=True); ap.add_argument("--expected",required=True)
    args=ap.parse_args(); out,exp=Path(args.outputs),Path(args.expected); checks=[]
    def add(item,ok,detail,kind="tolerance_numeric"):
        checks.append({"item":item,"status":"PASS" if ok else "MISMATCH","comparison":kind,"detail":detail})
    a=json.loads((out/"results.json").read_text()); b=json.loads((exp/"results.json").read_text()); diffs=[]
    def cmp(x,y,path=""):
        if isinstance(y,dict):
            for k in y:
                if k not in x: diffs.append(path+"/"+k+" missing")
                else: cmp(x[k],y[k],path+"/"+k)
        elif isinstance(y,list):
            if len(x)!=len(y) or not np.allclose(x,y,rtol=1e-9,atol=1e-9): diffs.append(path)
        elif isinstance(y,(int,float)):
            if not np.isclose(x,y,rtol=1e-9,atol=1e-9): diffs.append(f"{path}: {x} != {y}")
        elif x!=y: diffs.append(path)
    cmp(a,b); add("Primary and historical result metrics",not diffs,"; ".join(diffs[:30]))
    for spec in ["equal7d","historical"]:
        for family in ["primary","common"]:
            da=pd.read_csv(out/f"{spec}_{family}_bootstrap.csv"); db=pd.read_csv(exp/f"{spec}_{family}_bootstrap.csv")
            ok=da.shape==db.shape and list(da.columns)==list(db.columns) and np.allclose(da.to_numpy(),db.to_numpy(),rtol=1e-10,atol=1e-10)
            add(f"{spec}/{family} bootstrap",ok,f"actual={da.shape}, expected={db.shape}, seed=20261002")
        for name in ["reference_matrix","threshold","wave"]:
            da=pd.read_csv(out/f"{spec}_{name}.csv"); db=pd.read_csv(exp/f"{spec}_{name}.csv")
            add(f"{spec}/{name}",da.equals(db),f"shape={da.shape}; columns={list(da.columns)}","exact_typed_cell_equality")
    da=pd.read_csv(out/"temporal_three_state.csv",index_col=0); db=pd.read_csv(exp/"temporal_three_state.csv",index_col=0)
    add("Temporal three-state matrix",da.equals(db),f"actual={da.values.tolist()}","exact_integer")
    ext=json.loads((out/"extended_panel_comparison.json").read_text()); add("CL/CLK/CLKG/zero/threshold/component extended audit",ext["status"]=="PASS","; ".join(ext["mismatches"][:30]))
    ms=json.loads((out/"watch_models_67_summary.json").read_text()); add("67 models / 536 displayed numeric fields",ms["mismatched"]==0,json.dumps(ms))
    for name in ["S28_wave_reference_prevalence.csv","S29_zero_configuration_reclassification.csv"]:
        da=pd.read_csv(out/name); db=pd.read_csv(exp/name)
        add(name,da.equals(db),f"shape={da.shape}; all displayed cells compared","exact_typed_cell_equality")
    da=pd.read_csv(out/"S30_historical_bootstrap_summary.csv"); db=pd.read_csv(exp/"S30_historical_bootstrap_summary.csv")
    ints=da[["Numerator","Denominator"]].equals(db[["Numerator","Denominator"]])
    strings=da[["Metric","Display"]].equals(db[["Metric","Display"]])
    floats=np.allclose(da[["Estimate","CI_lower","CI_upper"]],db[["Estimate","CI_lower","CI_upper"]],rtol=1e-10,atol=1e-10)
    add("S30_historical_bootstrap_summary.csv",ints and strings and floats,f"integers={ints}, display={strings}, floats={floats}","exact_integer_and_display_plus_float_tolerance")
    for name in ["Figure2.png","Figure3.png","Figure4.png","Figure5.png","FigureS1.png","FigureS2.png","FigureS3.png","FigureS4.png","FigureS5.png"]:
        p=out/"figures"/name; add(name,p.exists() and p.stat().st_size>10000,"generated from aggregate outputs; visual QA recorded separately","file_and_visual_QA_separate")
    repo=out.parent
    p=repo/"manuscript_assets/figures/Figure1.png"; add("Figure1",p.exists() and p.stat().st_size>10000,"Conceptual/manuscript-only; no computational reproduction claimed","noncomputed_conceptual")
    for name in ["Table1","S1","S2","S12","S19","S21","S22","S23","S24","S25","S26"]:
        add(name,True,"Schema/provenance/literature/model-specification table; see trace matrix","manuscript_only_or_schema")
    summary={"checks":len(checks),"passed":sum(c["status"]=="PASS" for c in checks),"mismatched":sum(c["status"]!="PASS" for c in checks)}
    pd.DataFrame(checks).to_csv(out/"validation_checks.csv",index=False)
    (out/"validation_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if summary["mismatched"]: raise SystemExit(2)


if __name__=="__main__": main()
