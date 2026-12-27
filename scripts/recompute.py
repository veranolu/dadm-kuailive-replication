import pandas as pd,numpy as np, pathlib,json,sys
root=pathlib.Path(sys.argv[1]); out=pathlib.Path(__file__).resolve().parents[1]/"outputs"; out.mkdir(exist_ok=True)
results={}; frames={}
for name,path in [('equal7d','02_EQUAL_LENGTH_PANEL/PANELS/kuailive_panel_balanced.csv'),('historical','01_HISTORICAL_PANEL/HISTORICAL_MAIN/kuailive_panel_balanced.csv')]:
 p=pd.read_csv(root/path); cols=['comment_count','click_count','like_count']; p=p.sort_values(['user_id','wave']); assert not p.duplicated(['user_id','wave']).any(); assert p.groupby('user_id').size().eq(3).all(); assert p[cols].notna().all().all() and (p[cols]>=0).all().all() and (p[cols]%1==0).all().all()
 q=p[['user_id','wave']+cols].copy(); q[cols]=q[cols].astype('int64'); nxt=q.groupby('user_id')[cols].shift(-1); keep=nxt.notna().all(axis=1); q=q.loc[keep].copy(); nxt=nxt.loc[keep].astype('int64'); c,k,l=q[cols].to_numpy().T; C,K,L=nxt[cols].to_numpy().T; dc,dk,dl=C-c,K-k,L-l; g=dc>0
 for ref,b,B in [('CLK',k+l,K+L),('CL',l,L)]:
  d=(c+b>0)&(C+B>0); cross=c*B-C*b; q[ref]=np.where(~d,'U',np.where(g&(cross>0),'G','N')); q[ref+'_defined']=d; q[ref+'_cross']=cross
 q['growth']=g; q['dc']=dc;q['dk']=dk;q['dl']=dl; q['share_change']=np.divide(-q.CLK_cross,(c+k+l)*(C+K+L),out=np.full(len(q),np.nan),where=q.CLK_defined)
 a=q[g&q.CLK_defined]; m=a[a.CL_defined]; w=a[a.CLK=='G']; matrix=pd.crosstab(m.CL,m.CLK).reindex(index=['N','G'],columns=['N','G'],fill_value=0); matrix.to_csv(out/f'{name}_reference_matrix.csv');
 metrics={'users':p.user_id.nunique(),'records':len(p),'transitions':len(q),'growth':int(g.sum()),'admissible':len(a),'gwkp':len(w),'ties':int((a.CLK_cross==0).sum()),'common':len(m),'CL_gwkp':int((m.CL=='G').sum()),'CLK_common_gwkp':int((m.CLK=='G').sum()),'switches':int((m.CL!=m.CLK).sum()),'component':{'click_positive':int((w.dk>0).sum()),'like_positive':int((w.dl>0).sum()),'both_positive':int(((w.dk>0)&(w.dl>0)).sum()),'surrounding_increment_gt_focal':int((w.dk+w.dl>w.dc).sum()),'mean_dc':w.dc.mean(),'mean_dk':w.dk.mean(),'mean_dl':w.dl.mean(),'click_fraction_net_increment':w.dk.sum()/(w.dk+w.dl).sum()}}
 # user cluster bootstrap, separate eligible universes; paired differences use same resample
 rng=np.random.default_rng(20261002)
 for label,df,indicators in [('primary',a,{'prevalence':a.CLK=='G'}),('common',m,{'CL':m.CL=='G','CLK':m.CLK=='G','gap':(m.CL=='G').astype(int)-(m.CLK=='G').astype(int),'switch':m.CL!=m.CLK})]:
  z=pd.DataFrame({'user':df.user_id,'n':1,**{key:val.astype(int) for key,val in indicators.items()}}).groupby('user').sum().to_numpy(); draws=[]
  for j in range(5000):
   sums=z[rng.integers(0,len(z),len(z))].sum(axis=0);draws.append(sums[1:]/sums[0])
  draws=pd.DataFrame(draws,columns=list(indicators));draws.to_csv(out/f'{name}_{label}_bootstrap.csv',index=False);metrics[label+'_CI']={key:draws[key].quantile([.025,.975]).tolist() for key in draws};metrics[label+'_clusters']=len(z)
 rows=[]
 for threshold in [1,2,3]:
  sub=a[a.dc>=threshold]
  for margin in [0,.01,.02]:
   n=int((sub.share_change < -margin).sum());rows.append([threshold,margin,len(sub),n,n/len(sub)])
 pd.DataFrame(rows,columns=['min_dc','margin','n','gwkp','rate']).to_csv(out/f'{name}_threshold.csv',index=False)
 q.groupby('wave').apply(lambda x: pd.Series({'growth':x.growth.sum(),'admissible':(x.growth&x.CLK_defined).sum(),'gwkp':(x.CLK=='G').sum()}),include_groups=False).to_csv(out/f'{name}_wave.csv'); results[name]=metrics;frames[name]=q
j=frames['historical'].merge(frames['equal7d'],on=['user_id','wave'],suffixes=('_h','_e')); pd.crosstab(j.CLK_h,j.CLK_e).to_csv(out/'temporal_three_state.csv'); print(pd.crosstab(j.CLK_h,j.CLK_e)); print(json.dumps(results,indent=2));(out/'results.json').write_text(json.dumps(results,indent=2))
