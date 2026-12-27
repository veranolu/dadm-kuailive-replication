"""Independent NumPy HC1 numerical backend, using K04's registered design/sample construction."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from math import erfc,sqrt
from statistics import NormalDist
def fit_numeric(d,pred,raw_linear):
    y=d.y.to_numpy(dtype=float); X=d[['D']+pred].to_numpy(dtype=float)
    ymean=y.mean(); centered=X-X.mean(axis=0); scales=np.sqrt((centered**2).mean(axis=0));scales[scales==0]=1
    Z=np.column_stack([np.ones(len(y)),centered/scales]); yy=y-ymean
    b=np.linalg.lstsq(Z,yy,rcond=None)[0];u=yy-Z@b;n,k=Z.shape
    A=np.linalg.pinv(Z); C=(A*u)@(A*u).T*n/(n-k)
    beta=b[1]/scales[0]; se=sqrt(C[1,1])/scales[0];z=NormalDist().inv_cdf(.975)
    return {'N':n,'coefficient_D':beta,'robust_SE':se,'CI_lower':beta-z*se,'CI_upper':beta+z*se,'p_value':erfc(abs(beta/se)/sqrt(2)),'R_squared':1-(u@u)/(yy@yy)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--panels-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    src=(a.repo/'scripts/models_67.py').read_text().replace('import statsmodels.api as sm','')
    start=src.index('    if raw_linear:\n        # Algebraically');end=src.index('\n\n\ndef main()',start)
    src=src[:start]+'''    return {"model_id":r.model_id,"N_GWKP":n_gwkp,**fit_numeric(d,pred,raw_linear)}'''+src[end:]
    ns={'__name__':'audit_only','fit_numeric':fit_numeric};exec(compile(src,'K04_design_builder','exec'),ns)
    specs=pd.read_csv(a.repo/'expected/model_specifications_67.csv')
    panels={i: ns['transitions'](pd.read_csv(a.panels_root/j)) for i,j in [('equal7d','02_EQUAL_LENGTH_PANEL/PANELS/kuailive_panel_balanced.csv'),('historical','01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv')]}
    actual=pd.DataFrame(ns['fit_one'](panels['equal7d' if r.time_specification=='equal7d' else 'historical'],r) for _,r in specs.iterrows())
    cols=['N','N_GWKP','coefficient_D','robust_SE','CI_lower','CI_upper','p_value','R_squared']
    errors=specs[['model_id']+cols].merge(actual,on='model_id',suffixes=('_expected','_actual'))
    for c in cols:errors[c+'_abs_error']=(errors[c+'_actual']-errors[c+'_expected']).abs()
    ok=pd.DataFrame({c:errors[c+'_abs_error']<=(0 if c in ['N','N_GWKP'] else 5.000001e-7) for c in cols})
    report={'models':len(errors),'model_pass':int(ok.all(axis=1).sum()),'fields':ok.size,'fields_pass':int(ok.to_numpy().sum()),'max_absolute_errors':{c:float(errors[c+'_abs_error'].max()) for c in cols},'mismatch_models':errors.loc[~ok.all(axis=1),'model_id'].tolist(),'boundary':'Uses K04 registered design/sample construction, independently computes OLS/HC1 in NumPy; not original pipeline or raw-event run.'}
    a.out.mkdir(parents=True,exist_ok=True);errors.to_csv(a.out/'P4_K04_OLS_Independent_Comparison.csv',index=False);(a.out/'P4_K04_OLS_Independent_Summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
