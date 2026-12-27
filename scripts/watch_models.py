import sys, pathlib, numpy as np, pandas as pd, statsmodels.api as sm
p=pd.read_csv(sys.argv[1]); w=p.pivot(index='user_id',columns='wave'); c=w.comment_count;k=w.click_count;l=w.like_count
keep=(c[2]>c[1]) & ((c[1]+k[1]+l[1])>0) & ((c[2]+k[2]+l[2])>0)
d=pd.DataFrame({'D':(c[1]*(k[2]+l[2])>c[2]*(k[1]+l[1])).astype(int),'dlC':np.log1p(c[2])-np.log1p(c[1]),'dC':c[2]-c[1]})[keep]
rows=[]
for i,(v,adj) in enumerate([('total',[]),('total',['dlC']),('total',['dC']),('mean',['dlC']),('median',['dlC'])],1):
 a=d.copy(); t=w['watch_time_'+v];a['y']=np.log1p(t[3]);a['lW2']=np.log1p(t[2]);a=a[['y','lW2','D']+adj].dropna(); m=sm.OLS(a.y,sm.add_constant(a.drop(columns='y'))).fit(cov_type='HC1');rows.append(dict(model='M'+str(i),N=len(a),N_GWKP=int(a.D.sum()),coefficient_D=m.params.D,robust_SE=m.bse.D,p_value=m.pvalues.D,CI_lower=m.conf_int().loc['D',0],CI_upper=m.conf_int().loc['D',1]))
out=pathlib.Path(__file__).resolve().parents[1]/'outputs';out.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(out/'watch_models.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
