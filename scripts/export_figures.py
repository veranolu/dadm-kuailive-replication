#!/usr/bin/env python3
"""Generate V6.5 quantitative and evidence-summary figures from aggregates.

Figure 1 is a noncomputed conceptual manuscript asset. Figure 5 combines a
schematic DADM panel with computed aggregate evidence. Figure S5 is an evidence
summary. No model, estimand, sample, or numerical result is changed here.
"""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, FancyBboxPatch
import numpy as np
import pandas as pd


def save(f, path):
    f.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(f)


def reclassification_heatmap(matrix, path):
    a = np.asarray(matrix, dtype=int); total = int(a.sum())
    f, ax = plt.subplots(figsize=(6.4, 4.6), dpi=300)
    ax.imshow(a, cmap="Blues", aspect="equal")
    ax.set_xticks(range(2), ["Non-GWKP", "GWKP"], fontsize=10)
    ax.set_yticks(range(2), ["Non-GWKP", "GWKP"], fontsize=10)
    ax.set_xlabel("CLK (clicks included)", fontsize=11)
    ax.set_ylabel("CL (clicks excluded)", fontsize=11)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{a[i,j]:,}\n{100*a[i,j]/total:.2f}%", ha="center", va="center",
                    fontsize=12, color="white" if a[i,j] > a.max()*.55 else "black")
    for s in ax.spines.values(): s.set_visible(True)
    f.tight_layout(); save(f, path)


def temporal_comparison(results, path):
    names = ["equal7d", "historical"]
    prevalence = [100*results[n]["gwkp"]/results[n]["admissible"] for n in names]
    gap = [100*(results[n]["CL_gwkp"]-results[n]["CLK_common_gwkp"])/results[n]["common"] for n in names]
    switching = [100*results[n]["switches"]/results[n]["common"] for n in names]
    values = np.asarray([prevalence, gap, switching]); x = np.arange(3); width = .36
    f, ax = plt.subplots(figsize=(8, 4.2), dpi=300)
    ax.bar(x-width/2, values[:,0], width, label="Equal seven-day", color="#1f77b4")
    ax.bar(x+width/2, values[:,1], width, label="Historical", color="#ff7f0e")
    ax.set_xticks(x, ["CLK prevalence (%)", "CL–CLK gap (pp)", "Switching (%)"], fontsize=10)
    ax.set_ylim(0, max(28, float(values.max())*1.25)); ax.tick_params(axis="y", labelsize=10)
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    f.tight_layout(); save(f, path)


def threshold_heatmap(threshold, path):
    rates = threshold.pivot(index="min_dc", columns="margin", values="rate").loc[[1,2,3],[0.,.01,.02]]
    a = 100*rates.to_numpy(); f, ax = plt.subplots(figsize=(6.4,4.2), dpi=300)
    ax.imshow(a, cmap="Blues", aspect="auto")
    ax.set_xticks(range(3), ["Strict decline", ">1 pp", ">2 pp"], fontsize=10)
    ax.set_yticks(range(3), ["ΔC ≥ 1", "ΔC ≥ 2", "ΔC ≥ 3"], fontsize=10)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f"{a[i,j]:.2f}%",ha="center",va="center",fontsize=11,
                    color="white" if j == 0 else "black")
    for s in ax.spines.values(): s.set_visible(True)
    f.tight_layout(); save(f, path)


def admissibility_flow(results, path):
    r = results["equal7d"]; nominal = int(r["transitions"]); growth = int(r["growth"])
    admissible = int(r["admissible"]); common = int(r["common"])
    undefined = growth-admissible; clk_only = admissible-common
    assert growth == undefined+clk_only+common
    f, ax = plt.subplots(figsize=(8,4.8), dpi=300); ax.axis("off"); edge = "#607d8b"
    box = dict(boxstyle="round,pad=0.45", fc="#edf3f8", ec=edge, lw=1.4)
    ax.text(.5,.9,f"{nominal:,} nominal transitions",ha="center",va="center",fontsize=12,bbox=box)
    ax.text(.5,.68,f"{growth:,} comment-growth transitions",ha="center",va="center",fontsize=12,bbox=box)
    ax.annotate("",xy=(.5,.75),xytext=(.5,.83),arrowprops=dict(arrowstyle="->",color=edge,lw=1.4))
    for x,text,color in [(.17,f"{undefined:,}\nUndefined in both","#f5f2f2"),(.5,f"{clk_only:,}\nCLK only defined","#edf3f8"),(.83,f"{common:,}\nCL and CLK defined","#e8f4ed")]:
        ax.text(x,.38,text,ha="center",va="center",fontsize=11,bbox=dict(boxstyle="round,pad=0.55",fc=color,ec=edge,lw=1.4))
        ax.annotate("",xy=(x,.47),xytext=(.5,.61),arrowprops=dict(arrowstyle="->",color=edge,lw=1.4))
    ax.text(.5,.18,f"CLK admissible: {clk_only:,} + {common:,} = {admissible:,}",ha="center",fontsize=12,fontweight="bold")
    ax.text(.5,.07,f"CL admissible = common domain: {common:,}",ha="center",fontsize=11)
    ax.set(xlim=(0,1),ylim=(0,1)); f.tight_layout(); save(f,path)


def ribbon(ax, x0, y0, x1, y1, width0, width1, color):
    verts = [(x0,y0-width0/2),(.5,y0-width0/2),(.5,y1-width1/2),(x1,y1-width1/2),
             (x1,y1+width1/2),(.5,y1+width1/2),(.5,y0+width0/2),(x0,y0+width0/2),(x0,y0-width0/2)]
    codes = [MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.LINETO,
             MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts,codes),fc=color,ec="none",alpha=.8))


def sankey_figure(matrix, path):
    a = np.asarray(matrix,dtype=int); total = int(a.sum()); assert total == 11068
    left = a.sum(axis=1); right = a.sum(axis=0)
    f, ax = plt.subplots(figsize=(9.2,5.4),dpi=300); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    yl = {0:.72,1:.28}; yr = {0:.72,1:.28}
    colors = {(0,0):"#80bfe8",(0,1):"#f2bd55",(1,0):"#a985d8",(1,1):"#e884a2"}
    for i in range(2):
        for j in range(2):
            ribbon(ax,.27,yl[i],.73,yr[j],.19*a[i,j]/max(left),.19*a[i,j]/max(right),colors[(i,j)])
    for side, yy, counts, title in [(.18,yl,left,"CL reference system\n(comments + likes)"),(.82,yr,right,"CLK reference system\n(comments + clicks + likes)")]:
        ax.text(side,.99,title,ha="center",va="top",fontsize=11,fontweight="bold")
        for state in [0,1]:
            label = "Keeping pace" if state == 0 else "Growth without\nkeeping pace (GWKP)"
            ax.text(side,yy[state],f"{label}\n{counts[state]:,} ({100*counts[state]/total:.2f}%)",
                    ha="center",va="center",fontsize=11,bbox=dict(boxstyle="round,pad=.6",fc="#eef6fb" if state==0 else "#fdeef2",ec="#527d96"))
    ax.text(.5,.86,f"N = {total:,} common-domain\nfocal-growth transitions",ha="center",va="center",fontsize=10,
            bbox=dict(fc="white",ec="#999",boxstyle="round,pad=.3"))
    for (i,j), label, y in [((0,1),"Enter GWKP",.61),((1,0),"Exit GWKP",.40)]:
        ax.text(.5,y,f"{label}: {a[i,j]:,} ({100*a[i,j]/total:.2f}%)",ha="center",va="center",fontsize=10,
                bbox=dict(fc="white",ec=colors[(i,j)],boxstyle="round,pad=.3"))
    ax.text(.5,.035,f"Reclassified: {a[0,1]+a[1,0]:,} ({100*(a[0,1]+a[1,0])/total:.2f}%)   |   CL–CLK gap: {100*(left[1]-right[1])/total:.2f} pp",
            ha="center",fontsize=11,fontweight="bold")
    f.tight_layout(); save(f,path)
    pd.DataFrame(a,index=["CL Non-GWKP","CL GWKP"],columns=["CLK Non-GWKP","CLK GWKP"]).to_csv(Path(path).parent/"Figure2_source_matrix.csv")


def box(ax, xy, wh, text, fontsize=10, fc="#f7f7f7", weight="normal"):
    x,y=xy; w,h=wh
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.012",fc=fc,ec="#777",lw=1.1))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fontsize,fontweight=weight,wrap=True)


def figure5(results, panel, models, path):
    r=results["equal7d"]; a=np.asarray(panel["equal"]["matrix"]); total=int(a.sum())
    f=plt.figure(figsize=(14,7),dpi=300); gs=f.add_gridspec(1,3,width_ratios=[1.1,1,1],wspace=.32)
    ax=f.add_subplot(gs[0,0]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.set_title("I. Observable dual-axis\ntransition space",fontsize=11,fontweight="bold",loc="center",pad=12)
    ax.axvspan(.5,1,ymin=.5,ymax=1,color="#e3f1fc"); ax.axvspan(.5,1,ymin=0,ymax=.5,color="#fdecef")
    ax.axhline(.5,color="black"); ax.axvline(.5,color="black")
    ax.annotate("",xy=(1,.5),xytext=(0,.5),arrowprops=dict(arrowstyle="->")); ax.annotate("",xy=(.5,1),xytext=(.5,0),arrowprops=dict(arrowstyle="->"))
    ax.text(.74,.76,"Growth while\nkeeping pace\nΔC > 0, ΔP ≥ 0",ha="center",fontsize=9,fontweight="bold")
    ax.text(.74,.23,"Growth without\nkeeping pace\nΔC > 0, ΔP < 0",ha="center",fontsize=9,fontweight="bold")
    ax.text(.25,.23,"Non-growth\ntransitions\nΔC ≤ 0",ha="center",fontsize=9)
    ax.text(.5,-.04,"Behavioral expansion (ΔC)",ha="center",fontsize=11); ax.text(-.06,.5,"Relative-share change (ΔP)",rotation=90,va="center",fontsize=11)
    ax.text(.03,.04,"Schematic directions;\nnot estimated trajectories.",fontsize=9,color="#555")
    ax=f.add_subplot(gs[0,1]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.set_title("II. Reference-system\ndependence",fontsize=11,fontweight="bold",loc="center",pad=12)
    box(ax,(.04,.73),(.92,.16),f"Common-admissible transitions\nN = {total:,}\nCL: {100*r['CL_gwkp']/total:.2f}%  |  CLK: {100*r['CLK_common_gwkp']/total:.2f}%",9,weight="bold")
    box(ax,(.04,.46),(.92,.17),f"Entries: {a[0,1]:,} ({100*a[0,1]/total:.2f}%)\nExits: {a[1,0]:,} ({100*a[1,0]/total:.2f}%)",9)
    box(ax,(.04,.25),(.92,.12),f"Reclassifications: {r['switches']:,}\n({100*r['switches']/total:.2f}%)",9,weight="bold")
    box(ax,(.04,.05),(.92,.12),f"CL − CLK = {100*(r['CL_gwkp']-r['CLK_common_gwkp'])/total:.2f}\npercentage points",9,fc="#fff5df",weight="bold")
    ax=f.add_subplot(gs[0,2]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off")
    ax.set_title("III. Subsequent watch\nassociations",fontsize=11,fontweight="bold",loc="center",pad=12)
    box(ax,(.04,.73),(.92,.15),f"Primary CLK: {r['gwkp']:,}/{r['admissible']:,}\n{100*r['gwkp']/r['admissible']:.2f}%",10,weight="bold")
    vals=models.set_index("model_id").loc[["EQ7D_M1","EQ7D_M2","EQ7D_M3","EQ7D_M4","EQ7D_M5"],"coefficient_D"]
    box(ax,(.04,.45),(.92,.18),"Total-duration models\n"+";  ".join(f"{v:+.4f}" for v in vals[:3])+"\nAll three 95% CIs include zero",9)
    box(ax,(.04,.20),(.92,.15),f"Mean event duration: {vals.iloc[3]:+.4f}\nMedian event duration: {vals.iloc[4]:+.4f}\nBoth 95% CIs exclude zero",9)
    box(ax,(.04,.02),(.92,.10),"Exploratory, noncausal associations",9,fc="#fff5df")
    save(f,path)


def figureS5(results, panel, models, path):
    r=results["equal7d"]; total=r["common"]
    f,axs=plt.subplots(1,3,figsize=(13,5.2),dpi=300)
    titles=["I. Identify GWKP","II. Test reference-system dependence","III. Examine watch associations"]
    for ax,title in zip(axs,titles): ax.set(xlim=(0,1),ylim=(0,1)); ax.axis("off"); ax.set_title(title,fontsize=12,fontweight="bold")
    box(axs[0],(.03,.63),(.94,.24),f"Primary CLK GWKP\n{r['gwkp']:,}/{r['admissible']:,} = {100*r['gwkp']/r['admissible']:.2f}%",13,weight="bold")
    lo,hi=r["primary_CI"]["prevalence"]
    box(axs[0],(.03,.35),(.94,.16),f"95% user-cluster bootstrap CI\n[{100*lo:.2f}%, {100*hi:.2f}%]",11)
    box(axs[0],(.03,.08),(.94,.16),"ΔC > 0 and ΔP(CLK) < 0\nPositive denominators at both endpoints",10)
    box(axs[1],(.03,.63),(.94,.24),f"Common domain: N = {total:,}\nCL {100*r['CL_gwkp']/total:.2f}%  |  CLK {100*r['CLK_common_gwkp']/total:.2f}%",12,weight="bold")
    box(axs[1],(.03,.35),(.94,.16),f"Entries: 730  |  Exits: 1,830\nSwitches: {r['switches']:,} ({100*r['switches']/total:.2f}%)",11)
    box(axs[1],(.03,.08),(.94,.16),f"CL − CLK = {100*(r['CL_gwkp']-r['CLK_common_gwkp'])/total:.2f} pp",12,fc="#fff5df",weight="bold")
    vals=models.set_index("model_id").loc[["EQ7D_M1","EQ7D_M2","EQ7D_M3","EQ7D_M4","EQ7D_M5"],"coefficient_D"]
    box(axs[2],(.03,.61),(.94,.26),"Total-duration models (N = 7,950; GWKP = 972)\n"+";  ".join(f"{v:+.4f}" for v in vals[:3])+"\nAll nominal 95% CIs include zero",10)
    box(axs[2],(.03,.29),(.94,.21),f"Mean: {vals.iloc[3]:+.4f}  |  Median: {vals.iloc[4]:+.4f}\nN = 7,925; GWKP = 970\nBoth nominal 95% CIs exclude zero",10)
    box(axs[2],(.03,.06),(.94,.13),"OLS · log1p(milliseconds) · HC1\nExploratory, noncausal",10,fc="#fff5df")
    f.tight_layout(); save(f,path)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--outputs",required=True); ap.add_argument("--expected",required=True)
    args=ap.parse_args(); out=Path(args.outputs); Path(args.expected)
    fig=out/"figures"; fig.mkdir(parents=True,exist_ok=True)
    results=json.loads((out/"results.json").read_text()); panel=json.loads((out/"extended_panel_actual.json").read_text())
    models=pd.read_csv(out/"watch_models_67_actual.csv")
    sankey_figure(panel["equal"]["matrix"],fig/"Figure2.png")
    reclassification_heatmap(panel["equal"]["matrix"],fig/"FigureS3.png")
    temporal_comparison(results,fig/"Figure3.png"); temporal_comparison(results,fig/"FigureS2.png")
    ids=["EQ7D_M1","EQ7D_M2","EQ7D_M3","EQ7D_M4","EQ7D_M5"]
    m=models.set_index("model_id").loc[ids].reset_index(); f,ax=plt.subplots(figsize=(7,4.5),dpi=300); y=np.arange(len(m))[::-1]
    ax.errorbar(m.coefficient_D,y,xerr=[m.coefficient_D-m.CI_lower,m.CI_upper-m.coefficient_D],fmt="o",color="#315d8c",capsize=4,markersize=6)
    ax.axvline(0,color="gray",lw=1,ls="--"); ax.set_yticks(y,["M1 Total","M2 Total","M3 Total","M4 Mean","M5 Median"],fontsize=10)
    ax.set_xlabel("GWKP coefficient (95% HC1 CI)",fontsize=11); ax.set_xlim(m.CI_lower.min()-.035,m.CI_upper.max()+.035); ax.tick_params(axis="x",labelsize=10)
    f.tight_layout(); save(f,fig/"Figure4.png")
    threshold_heatmap(pd.read_csv(out/"equal7d_threshold.csv"),fig/"FigureS1.png")
    admissibility_flow(results,fig/"FigureS4.png")
    figure5(results,panel,models,fig/"Figure5.png"); figureS5(results,panel,models,fig/"FigureS5.png")
    print("Wrote 9 computed/evidence-summary V6.5 figures; Figure 1 is conceptual only")


if __name__ == "__main__": main()
