import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

ROOT = str(Path(__file__).resolve().parents[1])
OUT = os.path.join(ROOT, 'analysis_outputs', 'wr_profiles')
plays = pd.read_csv(os.path.join(ROOT, 'analysis_outputs/wr_situation_screen/screen_play_data.csv'))
profiles = pd.read_csv(os.path.join(OUT, 'wr_median_movement_profiles_raw.csv'))

# Keep targeted/in-play receiving opportunities with usable separation.
d = plays[(plays['target'] == True) & plays['separation_at_pass_forward'].notna()].copy()
d['route_category'] = np.select([
    d['pass_length'].lt(7),
    d['pass_length'].between(7, 14, inclusive='both'),
    d['pass_length'].ge(15)], ['short', 'intermediate', 'deep'], default='unknown')
d = d[d.route_category != 'unknown']
d['yac_over_expected'] = d['yards_after_catch'] - d['expected_yards_after_catch']
d['post_catch_accel_proxy'] = d['yards_after_catch'] / (d['throw_seconds'].clip(lower=0.5))

# Player-by-route-category outcomes. Require >=10 targeted plays per cell.
g = d.groupby(['nfl_id','route_category'], as_index=False).agg(
    n_targets=('nfl_id','size'),
    separation=('separation_at_pass_forward','mean'),
    yac_over_expected=('yac_over_expected','mean'),
    post_catch_yards=('yards_after_catch','mean'),
    explosive_yac_rate=('yards_after_catch', lambda x: np.mean(x >= 10)),
    catch_rate=('rec_yards', lambda x: x.notna().mean()),
)
g = g[g.n_targets >= 10]
feat = [c for c in profiles.columns if c not in ['nfl_id','raw','adjusted'] and pd.api.types.is_numeric_dtype(profiles[c])]
rows=[]
for cat in ['short','intermediate','deep']:
    a = g[g.route_category == cat].merge(profiles[['nfl_id']+feat], on='nfl_id', how='inner')
    for f in feat:
        for y in ['separation','yac_over_expected','post_catch_yards','explosive_yac_rate','catch_rate']:
            x = a[[f,y]].dropna()
            if len(x) >= 20 and x[f].nunique()>1 and x[y].nunique()>1:
                rho,p = spearmanr(x[f],x[y])
                rows.append({'route_category':cat,'feature':f,'outcome':y,'rho':rho,'p_value':p,'n_players':len(x)})
res = pd.DataFrame(rows)
res['abs_rho'] = res.rho.abs()
res = res.sort_values(['route_category','outcome','abs_rho'], ascending=[True,True,False])
res.to_csv(os.path.join(OUT,'wr_route_category_movement_associations.csv'), index=False)
g.to_csv(os.path.join(OUT,'wr_route_category_player_outcomes.csv'), index=False)

# Standardized heatmap: identical feature/outcome axes and a shared color scale.
feature_order = feat
outcome_order = ['separation','yac_over_expected','post_catch_yards','explosive_yac_rate','catch_rate']
label_map = {
    'acceleration_duration_s':'Acceleration duration', 'average_braking_intensity_mps2':'Braking intensity',
    'braking_duration_s':'Braking duration', 'cut_angle_deg':'Cut angle', 'entry_speed_mps':'Entry speed',
    'high_velocity_duration_s':'High-velocity duration', 'maximum_velocity_mps':'Maximum velocity',
    'speed_retention_pct':'Speed retention', 'time_to_5_mps_s':'Time to 5 m/s', 'turn_duration_s':'Turn duration',
    'path_efficiency':'Path efficiency', 'lateral_forward_ratio':'Lateral/forward ratio',
    'movement_smoothness_jerk':'Movement smoothness'
}
outcome_labels = {'separation':'Separation','yac_over_expected':'YAC over expected','post_catch_yards':'Post-catch yards','explosive_yac_rate':'Explosive YAC rate','catch_rate':'Catch rate'}
fig, axes = plt.subplots(1,3, figsize=(18,8), sharex=True)
for ax,cat in zip(axes,['short','intermediate','deep']):
    z = res[res.route_category==cat].pivot_table(index='feature', columns='outcome', values='rho', aggfunc='first').reindex(index=feature_order, columns=outcome_order)
    z.index = [label_map.get(x,x) for x in z.index]
    z.columns = [outcome_labels.get(x,x) for x in z.columns]
    vals = z.values
    im = ax.imshow(vals, cmap='RdBu_r', vmin=-.5, vmax=.5, aspect='auto')
    ax.set_xticks(range(len(z.columns))); ax.set_xticklabels(z.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(z.index))); ax.set_yticklabels(z.index)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i,j]): ax.text(j,i,f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=8)
    if cat=='deep': fig.colorbar(im, ax=ax, label='Spearman ρ')
    ax.set_title(cat.title()+' routes'); ax.set_xlabel('NFL outcome'); ax.set_ylabel('Combine movement feature' if cat=='short' else '')
    ax.tick_params(axis='y', labelsize=8)
    # Save a standalone panel for easier presentation in the paper.
    fig_single, ax_single = plt.subplots(figsize=(7,8))
    im_single = ax_single.imshow(vals, cmap='RdBu_r', vmin=-.5, vmax=.5, aspect='auto')
    ax_single.set_xticks(range(len(z.columns))); ax_single.set_xticklabels(z.columns, rotation=45, ha='right')
    ax_single.set_yticks(range(len(z.index))); ax_single.set_yticklabels(z.index)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i,j]): ax_single.text(j,i,f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=8)
    ax_single.set_title(cat.title()+' routes'); ax_single.set_xlabel('NFL outcome'); ax_single.set_ylabel('Combine movement feature')
    fig_single.colorbar(im_single, ax=ax_single, label='Spearman ρ'); fig_single.tight_layout()
    fig_single.savefig(os.path.join(OUT,f'wr_{cat}_route_movement_associations.png'), dpi=220, bbox_inches='tight'); plt.close(fig_single)
fig.suptitle('Combine movement associations with WR NFL outcomes by route category\nPlayer cells require ≥10 targets; exploratory Spearman ρ', fontsize=15)
plt.tight_layout()
fig.savefig(os.path.join(OUT,'wr_route_category_movement_heatmap.png'), dpi=220, bbox_inches='tight')
print(res.head(20).to_string(index=False))
print('cells',len(g),'players',g.nfl_id.nunique(),'associations',len(res))
