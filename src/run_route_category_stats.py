import os
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

ROOT=str(Path(__file__).resolve().parents[1])
OUT=os.path.join(ROOT,'analysis_outputs','wr_profiles')
res=pd.read_csv(os.path.join(OUT,'wr_route_category_movement_associations.csv'))
p=res.p_value.to_numpy(); order=np.argsort(p); q=np.empty(len(p)); prev=1.0
for rank,idx in enumerate(order[::-1], start=1):
    q[idx]=min(prev, p[idx]*len(p)/(len(p)-rank+1)); prev=q[idx]
res['fdr_q_value']=q
res['bonferroni_p']=np.minimum(res.p_value*len(res),1.0)
res['significant_p05']=res.p_value<.05
res['significant_fdr05']=res.fdr_q_value<.05
res['significant_bonferroni05']=res.bonferroni_p<.05
res.to_csv(os.path.join(OUT,'wr_route_category_statistical_tests.csv'),index=False)

plays=pd.read_csv(os.path.join(ROOT,'analysis_outputs/wr_situation_screen/screen_play_data.csv'))
prof=pd.read_csv(os.path.join(OUT,'wr_median_movement_profiles_raw.csv'))
d=plays[(plays.target==True)&plays.separation_at_pass_forward.notna()].copy()
d['route_category']=np.select([d.pass_length.lt(7),d.pass_length.between(7,14),d.pass_length.ge(15)],['short','intermediate','deep'],default='unknown')
d=d[d.route_category!='unknown']; d['yac_over_expected']=d.yards_after_catch-d.expected_yards_after_catch
g=d.groupby(['nfl_id','route_category'],as_index=False).agg(n_targets=('nfl_id','size'),separation=('separation_at_pass_forward','mean'),yac_over_expected=('yac_over_expected','mean'),post_catch_yards=('yards_after_catch','mean'),explosive_yac_rate=('yards_after_catch',lambda x:np.mean(x>=10)),catch_rate=('rec_yards',lambda x:x.notna().mean()))
g=g[g.n_targets>=10]
top=res.sort_values('abs_rho',ascending=False).groupby(['route_category','outcome']).head(2)
rng=np.random.default_rng(20271207); ci=[]
for _,r in top.iterrows():
    a=g[g.route_category==r.route_category].merge(prof[['nfl_id',r.feature]],on='nfl_id').dropna(subset=[r.feature,r.outcome])
    x=a[r.feature].to_numpy(); y=a[r.outcome].to_numpy(); boots=[]
    for _ in range(3000):
        ix=rng.integers(0,len(a),len(a)); boots.append(spearmanr(x[ix],y[ix]).statistic)
    ci.append({**r.to_dict(),'bootstrap_ci_low':np.percentile(boots,2.5),'bootstrap_ci_high':np.percentile(boots,97.5),'bootstrap_n':len(a)})
pd.DataFrame(ci).to_csv(os.path.join(OUT,'wr_route_category_top_bootstrap_ci.csv'),index=False)
print('tests',len(res),'nominal',int(res.significant_p05.sum()),'fdr',int(res.significant_fdr05.sum()),'bonferroni',int(res.significant_bonferroni05.sum()))
print(res[res.significant_p05][['route_category','feature','outcome','rho','p_value','fdr_q_value','n_players']].sort_values('p_value').to_string(index=False))
