import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=str(Path(__file__).resolve().parents[1])
OUT=os.path.join(ROOT,'analysis_outputs','wr_profiles')
plt.rcParams.update({'font.size':10,'axes.titlesize':13,'axes.labelsize':10})

# 1. Drill participation
p=pd.read_csv(os.path.join(OUT,'wr_drill_participation_rates.csv')).sort_values('percent_completed')
fig,ax=plt.subplots(figsize=(10,7))
ax.barh(p.drill_name.str.replace('_',' ',regex=False).str.title(),p.percent_completed,color='#397eb8')
for i,v in enumerate(p.percent_completed): ax.text(v+0.8,i,f'{v:.0f}%',va='center',fontsize=9)
ax.set_xlim(0,108); ax.set_xlabel('Receivers completing drill (%)'); ax.set_title('Wide receiver Combine drill participation (n=106)')
ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(os.path.join(OUT,'wr_drill_participation.png'),dpi=220,bbox_inches='tight'); plt.close(fig)

# 2. Raw movement-feature distributions, with units in labels.
prof=pd.read_csv(os.path.join(OUT,'wr_median_movement_profiles_raw.csv'))
features=[c for c in prof.columns if c not in ['nfl_id','raw','adjusted'] and pd.api.types.is_numeric_dtype(prof[c])]
labels={'acceleration_duration_s':'Acceleration duration (s)','average_braking_intensity_mps2':'Braking intensity (m/s²)','braking_duration_s':'Braking duration (s)','cut_angle_deg':'Cut angle (degrees)','entry_speed_mps':'Entry speed (m/s)','high_velocity_duration_s':'High-velocity duration (s)','maximum_velocity_mps':'Maximum velocity (m/s)','speed_retention_pct':'Speed retention (%)','time_to_5_mps_s':'Time to 5 m/s (s)','turn_duration_s':'Turn duration (s)','path_efficiency':'Path efficiency','lateral_forward_ratio':'Lateral/forward ratio','movement_smoothness_jerk':'Movement smoothness (jerk)'}
fig,axes=plt.subplots(4,4,figsize=(15,12)); axes=axes.ravel()
for ax,f in zip(axes,features):
    ax.boxplot(prof[f].dropna(),vert=True,patch_artist=True,boxprops=dict(facecolor='#f0a35b'),medianprops=dict(color='#222',linewidth=2))
    ax.set_title(labels.get(f,f)); ax.set_xticks([]); ax.grid(axis='y',alpha=.2)
for ax in axes[len(features):]: ax.axis('off')
fig.suptitle('Raw Combine movement-feature distributions across wide receivers',fontsize=16,y=.995); fig.tight_layout(); fig.savefig(os.path.join(OUT,'wr_movement_feature_boxplots_raw.png'),dpi=220,bbox_inches='tight'); plt.close(fig)

# 3. NFL outcomes by route category; aggregate player cells to avoid target-volume domination.
d=pd.read_csv(os.path.join(OUT,'wr_route_category_player_outcomes.csv'))
cats=['short','intermediate','deep']; outcomes=[('separation','Separation (yards)'),('yac_over_expected','YAC over expected (yards)'),('post_catch_yards','Post-catch yards'),('catch_rate','Catch rate')]
fig,axes=plt.subplots(2,2,figsize=(12,9)); axes=axes.ravel(); colors=['#4c78a8','#f58518','#54a24b']
for ax,(col,title) in zip(axes,outcomes):
    vals=[d.loc[d.route_category==c,col].dropna().values for c in cats]
    bp=ax.boxplot(vals,tick_labels=['Short','Intermediate','Deep'],patch_artist=True,showfliers=False)
    for b,c in zip(bp['boxes'],colors): b.set_facecolor(c); b.set_alpha(.75)
    ax.set_title(title); ax.grid(axis='y',alpha=.25)
    if col=='catch_rate': ax.set_ylim(0,1)
fig.suptitle('NFL wide receiver outcomes by route-depth category',fontsize=16,y=.995); fig.tight_layout(); fig.savefig(os.path.join(OUT,'wr_nfl_outcome_distributions_by_route_category.png'),dpi=220,bbox_inches='tight'); plt.close(fig)

# 4. Focused player-level scatterplots for interpretable associations.
from scipy.stats import spearmanr
prof2=prof[['nfl_id']+features]
player_names=pd.read_csv(os.path.join(ROOT,'main_csvs/players.csv'))[['nfl_id','display_name']]
o=d.merge(prof2,on='nfl_id',how='inner').merge(player_names,on='nfl_id',how='left')
highlight={'Rome Odunze':'#00a6c7','Ryan Flournoy':'#00a6c7','Devaughn Vele':'#e0a400','Isaac TeSlaa':'#e0a400','Jayden Reed':'#e85d75','Demario Douglas':'#e85d75'}
choices=[('intermediate','maximum_velocity_mps','yac_over_expected','Maximum velocity (m/s)','YAC over expected (yards)'),
         ('short','turn_duration_s','yac_over_expected','Turn duration (s)','YAC over expected (yards)'),
         ('deep','braking_duration_s','separation','Braking duration (s)','Separation (yards)'),
         ('deep','cut_angle_deg','catch_rate','Cut angle (degrees)','Catch rate')]
fig,axes=plt.subplots(2,2,figsize=(12,9)); axes=axes.ravel()
for ax,(cat,x,y,xlab,ylab) in zip(axes,choices):
    z=o[o.route_category==cat][[x,y,'display_name']].dropna(); rho,pv=spearmanr(z[x],z[y])
    ax.scatter(z[x],z[y],s=34,alpha=.35,color='#397eb8',edgecolor='white',linewidth=.3)
    for nm,color in highlight.items():
        hit=z[z.display_name.eq(nm)] if 'display_name' in z.columns else pd.DataFrame()
        if not hit.empty:
            ax.scatter(hit[x],hit[y],s=85,color=color,edgecolor='black',linewidth=1.0,zorder=4)
            for _,rr in hit.iterrows():
                ax.annotate(nm,(rr[x],rr[y]),xytext=(5,5),textcoords='offset points',fontsize=7,color=color,weight='bold')
    if len(z)>=2:
        b,a=np.polyfit(z[x],z[y],1); xx=np.linspace(z[x].min(),z[x].max(),100); ax.plot(xx,a+b*xx,color='#d1493f',lw=2)
    ax.set_title(f'{cat.title()} routes'); ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.grid(alpha=.22)
    ax.text(.04,.95,f'ρ = {rho:.2f}\np = {pv:.3f}\nn = {len(z)}',transform=ax.transAxes,va='top',bbox=dict(facecolor='white',alpha=.82,edgecolor='none'))
fig.suptitle('Focused Combine movement–NFL outcome associations',fontsize=16,y=.995); fig.tight_layout(); fig.savefig(os.path.join(OUT,'wr_focused_movement_outcome_scatterplots.png'),dpi=220,bbox_inches='tight'); plt.close(fig)
print('created descriptive figures')
