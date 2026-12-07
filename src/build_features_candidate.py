"""Compute all 57 features from WR skill tracking. CSV authoring is in export_csv.mjs."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
from features import ROWS, FEATURES

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parents[1]/'main_csvs'
STAGE=ROOT/'intermediate';STAGE.mkdir(exist_ok=True)
KEY=['nfl_id','draft_year','drill_type','drill_name','event_id','attempt']
POST={'POST_CORNER_ROUTE_LEFT','POST_CORNER_ROUTE_RIGHT'}
NO_CUT={'GO_ROUTE_RIGHT','GAUNTLET_DRILL','RED_ZONE_FADE_RIGHT','OVER_SHOULDER_ADJUST'}
INVENTORY={i+1:k for i,k in enumerate(FEATURES)}
LANDMARKS=[]

def runs(mask):
    z=np.r_[False,mask,False].astype(int);return list(zip(np.where(np.diff(z)==1)[0],np.where(np.diff(z)==-1)[0]))

def crossing(t,v,threshold,hold,start=None,end=None):
    """First interpolated upward crossing; hold must be observed without dips."""
    for i,j in runs(v>=threshold):
        a=t[i]
        if i and v[i]!=v[i-1]:a=t[i-1]+(threshold-v[i-1])/(v[i]-v[i-1])*(t[i]-t[i-1])
        if start is not None:a=max(a,start)
        stop=t[j-1] if end is None else min(t[j-1],end)
        if stop-a>=hold-1e-9:return a
    return None

def window(t,v,a,b):
    if b<=a or a<t[0]-1e-8 or b>t[-1]+1e-8:return None,None
    tt=np.r_[a,t[(t>a)&(t<b)],b];return tt,np.interp(tt,t,v)

def mean(t,v,a,b):
    tt,vv=window(t,v,a,b)
    return np.nan if tt is None else float(np.trapezoid(vv,tt)/(b-a))

def angular_diff(a,b):return (a-b+np.pi)%(2*np.pi)-np.pi

def exposure(t,v,xy,mask,minimum):
    dt=np.diff(t);ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    return sum(float(dt[i:j].sum())>minimum+1e-8 for i,j in runs(mask)),float(dt[mask].sum()),float(ds[mask].sum())

def cut_at(t,v,xy,heading,c,lo,hi):
    tc=t[c]
    def pos(a):return np.array([np.interp(a,t,xy[:,k]) for k in [0,1]])
    vin=pos(tc-.25)-pos(tc-.75);vout=pos(tc+.75)-pos(tc+.25)
    if min(np.linalg.norm(vin),np.linalg.norm(vout))<.54864:return None
    entry=np.arctan2(vin[1],vin[0]);exit=np.arctan2(vout[1],vout[0]);angle=abs(angular_diff(exit,entry))
    if angle<np.deg2rad(20):return None
    begin=None;finish=None
    turn_sign=np.sign(angular_diff(exit,entry))
    for i in range(lo,c+1):
        j=np.searchsorted(t,t[i]+.2-1e-8)
        if j<=c and np.all(angular_diff(heading[i:j+1],entry)*turn_sign>=np.deg2rad(10)):
            begin=i;break
    if begin is None:return None
    for i in range(c,hi+1):
        j=np.searchsorted(t,t[i]+.2-1e-8)
        if j<len(t) and j<=hi and np.all(np.abs(angular_diff(heading[i:j+1],exit))<=np.deg2rad(10)):
            finish=i;break
    if finish is None or finish<=begin:return None
    if t[begin]-.3<t[0] or t[finish]+.3>t[-1]:return None
    change=np.diff(heading[begin:finish+1]);net=abs(heading[finish]-heading[begin])
    excess=(np.abs(change).sum()-net)/net if net>np.deg2rad(10) else np.nan
    monotonic=np.isfinite(excess) and excess<=.2
    a,b=t[begin],t[finish]
    centers=t[(t>=a)&(t+.2<=b+1e-8)]
    minimum=min((mean(t,v,s,s+.2) for s in centers),default=np.nan)
    entry_speed=mean(t,v,a-.3,a);exit_speed=mean(t,v,b,b+.3)
    distance=np.linalg.norm(np.diff(xy[begin:finish+1],axis=0),axis=1).sum()
    values={6:entry_speed,7:exit_speed,23:np.rad2deg(angle),24:b-a,25:b-tc,26:distance,
            27:distance/angle if monotonic else np.nan,28:100*minimum/entry_speed,
            39:max(0,excess) if np.isfinite(excess) else np.nan,46:angle/(b-a) if monotonic else np.nan}
    sign=np.sign(angular_diff(exit,entry));opposite=(np.diff(heading)*sign)<0
    corrections=0
    for i,j in runs(opposite[begin:finish]):
        i+=begin;j+=begin
        if t[j]-t[i]>=.2-1e-8 and abs(heading[j]-heading[i])>=np.deg2rad(10):corrections+=1
    values[40]=corrections
    if b+.5<=t[-1]+1e-8:
        values[29]=np.interp(b+.5,t,v)-v[finish];values[30]=values[29]/.5
    if v[finish]>=entry_speed:values[31]=0.
    else:
        rec=crossing(t,v,entry_speed,.3,start=b)
        if rec is not None:values[31]=rec-b
    dt=np.diff(t);acc=np.diff(v)/dt
    search=(t[:-1]>=a-1.5-1e-8)&(t[1:]<=b+1e-8)&(acc<=-1)
    bouts=[(i,j) for i,j in runs(search) if t[j]-t[i]>=.2-1e-8]
    brake=None
    if bouts:
        i,j=max(bouts,key=lambda ij:(v[ij[0]]-v[ij[1]],t[ij[0]]))
        loss=v[i]-v[j];dur=t[j]-t[i];dist=np.linalg.norm(np.diff(xy[i:j+1],axis=0),axis=1).sum()
        values.update({17:t[i]-tc,18:dur,19:dist,20:loss/dur,21:float(-acc[i:j].min()),22:loss,
                       47:(v[i]**2-v[j]**2)/(2*dist) if dist>0 else np.nan,48:.5*(v[i]**2-v[j]**2)})
        brake=(i,j)
    return dict(center=c,start=begin,end=finish,entry_direction=entry,values=values,brake=brake,monotonic=monotonic)

def identify_cuts(t,v,xy,heading,drill):
    if drill in NO_CUT:return [],'not_applicable'
    signed=np.full(len(t),np.nan)
    for i,tc in enumerate(t):
        if tc-t[0]<.85 or tc+.85>t[-1]:continue
        p=lambda a:np.array([np.interp(a,t,xy[:,k]) for k in [0,1]])
        a=p(tc)-p(tc-.5);b=p(tc+.5)-p(tc)
        if min(np.linalg.norm(a),np.linalg.norm(b))<.54864:continue
        signed[i]=angular_diff(np.arctan2(b[1],b[0]),np.arctan2(a[1],a[0]))
    magnitude=np.nan_to_num(np.abs(signed),nan=0)
    peaks,_=find_peaks(magnitude,height=np.deg2rad(20),prominence=np.deg2rad(8),distance=6)
    if drill in POST:
        pairs=[(a,b) for a in peaks for b in peaks if b>a and t[b]-t[a]>=1.0 and signed[a]*signed[b]<0]
        if not pairs:return [],'two_opposite_cuts_not_identified'
        a,b=max(pairs,key=lambda z:magnitude[z[0]]+magnitude[z[1]])
        if t[b]-t[a]<1.5:return [],'cut_windows_overlap'
        centers=[a,b]
    else:
        if not len(peaks):return [],'no_candidate_cut'
        centers=[int(peaks[np.argmax(magnitude[peaks])])]
    cuts=[]
    for k,c in enumerate(centers):
        lo=np.searchsorted(t,t[c]-1.25);hi=min(len(t)-1,np.searchsorted(t,t[c]+1.25))
        if k:lo=max(lo,(centers[k-1]+c)//2)
        if k+1<len(centers):hi=min(hi,(c+centers[k+1])//2)
        cut=cut_at(t,v,xy,heading,c,lo,hi)
        if cut is None:return [],'turn_boundaries_not_identified'
        cuts.append(cut)
    if len(cuts)==2 and cuts[0]['end']>=cuts[1]['start']:return [],'turn_boundaries_overlap'
    return cuts,'candidate_unreviewed'

def sparc(t,v):
    if len(t)<30 or t[-1]-t[0]<3:return np.nan
    dt=float(np.median(np.diff(t)));nfft=2**(int(np.ceil(np.log2(len(v))))+4)
    spectrum=np.abs(np.fft.rfft(v,nfft));freq=np.fft.rfftfreq(nfft,dt)
    if spectrum[0]<=0:return np.nan
    spectrum/=spectrum[0];use=(freq<=min(4,.5/dt))&(spectrum>=.05)
    if not use.any():return np.nan
    last=np.flatnonzero(use)[-1]
    if last<2:return np.nan
    f=freq[:last+1];s=spectrum[:last+1]
    return float(-np.sum(np.sqrt((np.diff(f)/f[-1])**2+np.diff(s)**2)))

def process(g,meta):
    result={**meta,**{f:np.nan for f in FEATURES}}
    reason={f:'requires_identified_cut' for f in FEATURES}
    for n in [32]:reason[INVENTORY[n]]='comeback_only'
    for n in range(33,37):reason[INVENTORY[n]]='post_corner_only'
    for n in [49,50,51,52,53,55]:reason[INVENTORY[n]]='requires_weight_and_movement'
    for n in [56,57]:reason[INVENTORY[n]]='requires_height_and_movement'
    def put(n,value,why='not_observed'):
        key=INVENTORY[n]
        if value is not None and np.isfinite(value):result[key]=float(value);reason[key]='available'
        else:reason[key]=why
    g=g.sort_values('time').drop_duplicates()
    timestamps=pd.to_datetime(g.time);rawt=(timestamps-timestamps.iloc[0]).dt.total_seconds().to_numpy()
    rawv=g.s.to_numpy()*.9144;rawxy=g[['x','y']].to_numpy()*.9144
    result.update(raw_frames=len(g),raw_duration_s=float(rawt[-1]),segment_status='not_processed',cut_status='not_processed',cut_count=0,physics_status='not_processed')
    def reject(message):
        result.update(segment_status=message,cut_status='unavailable',physics_status='unavailable')
        return result,{f:message for f in FEATURES},None
    if len(g)<10 or not np.isfinite(np.c_[rawt,rawv,rawxy]).all():return reject('insufficient_or_nonfinite_tracking')
    if np.any(np.diff(rawt)<=0):return reject('conflicting_duplicate_timestamps')
    if np.max(np.diff(rawt))>.150001:return reject('tracking_gap_over_0_15_s')
    starts=[i for i in range(len(rawv)-2) if np.all(rawv[i:i+3]>=.9144)]
    onset=None
    if starts and rawv[0]<.9144:
        i=starts[0]
        if i>0:onset=float(np.interp(.9144,rawv[i-1:i+1],rawt[i-1:i+1]))
    begin=onset if onset is not None else rawt[0]
    # Only trailing low-speed observations are trimmed. No claim of video-verified drill completion.
    moving=np.flatnonzero(rawv>=.9144)
    if not len(moving):return reject('no_sustained_movement')
    finish=rawt[moving[-1]]
    if finish-begin<1:return reject('active_segment_under_1_s')
    t=np.arange(begin,finish+.000001,.1)
    if len(t)<10:return reject('active_segment_under_10_frames')
    xy=np.c_[np.interp(t,rawt,rawxy[:,0]),np.interp(t,rawt,rawxy[:,1])]
    smooth=pd.Series(rawv).rolling(5,center=True,min_periods=1).mean().to_numpy()
    v=np.interp(t,rawt,smooth);dt=np.diff(t);ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    result.update(segment_status='active_recording_unreviewed',onset_status='detected' if onset is not None else 'already_moving_or_no_onset',segment_start_s=float(t[0]),segment_end_s=float(t[-1]),segment_duration_s=float(t[-1]-t[0]),active_frames=len(t),segment_distance_m=float(ds.sum()))
    put(1,v.max())
    for n,threshold in [(2,3),(3,5),(4,7)]:
        cross=crossing(t,v,threshold,.2) if onset is not None else None
        put(n,cross-onset if cross is not None else None,'onset_unavailable' if onset is None else 'threshold_not_reached_for_0_2_s')
    put(5,np.interp(onset+1,t,v)-np.interp(onset,t,v) if onset is not None and onset+1<=t[-1] else None,'onset_or_first_second_unavailable')
    acc=np.diff(v)/dt
    for mask,count,duration,distance in [(acc>=3.5,11,13,15),(acc<=-3.5,12,14,16)]:
        n,d,l=exposure(t,v,xy,mask,.3);put(count,n);put(duration,d);put(distance,l)
    vm=mean(t,v,t[0],t[-1]);var=mean(t,(v-vm)**2,t[0],t[-1]);put(37,100*np.sqrt(var)/vm)
    put(42,sparc(t,v),'segment_too_short_for_sparc')
    sx=UnivariateSpline(t,xy[:,0],s=len(t)*.03**2);sy=UnivariateSpline(t,xy[:,1],s=len(t)*.03**2)
    position=np.c_[sx(t),sy(t)];velocity=np.c_[sx(t,1),sy(t,1)];acceleration=np.c_[sx(t,2),sy(t,2)]
    pv=np.linalg.norm(velocity,axis=1)
    heading=np.unwrap(np.arctan2(velocity[:,1],velocity[:,0]))
    disagreement=float(np.median(np.abs(pv-v))/max(np.median(v),.1))
    fit_error=float(np.max(np.linalg.norm(position-xy,axis=1)))
    result.update(position_speed_relative_disagreement=disagreement,position_fit_max_error_m=fit_error)
    cuts,status=identify_cuts(t,v,xy,heading,meta['drill_name'])
    result.update(cut_status=status,cut_count=len(cuts))
    if not cuts:
        for n in list(range(6,8))+list(range(17,37))+[39,40,41,43,44,45,46,47,48,49,50,51,52,53,54,55,56]:
            reason[INVENTORY[n]]=status
    if cuts:
        primary=cuts[0] # Post-corner generic cut columns always refer to FIRST cut.
        for n,value in primary['values'].items():put(n,value,'nonmonotonic_or_incomplete_phase')
        for order,c in enumerate(cuts,1):
            i,j=c['start'],c['end']
            LANDMARKS.append({**{k:meta[k] for k in KEY},'cut_order':order,'cut_status':'candidate_unreviewed','center_s':float(t[c['center']]),'turn_start_s':float(t[i]),'turn_end_s':float(t[j]),'entry_direction_rad':float(c['entry_direction']),'cut_angle_deg':c['values'][23],'speed_retention_pct':c['values'][28]})
        i,j=primary['start'],primary['end'];a,b=t[i],t[j]
        if 31 not in primary['values']:reason[INVENTORY[31]]='recovery_not_observed'
        if meta['drill_name']=='COMEBACK_ROUTE_RIGHT' and primary['brake'] is not None:
            bi,_=primary['brake'];projection=velocity@np.array([np.cos(primary['entry_direction']),np.sin(primary['entry_direction'])])
            ret=crossing(t,-projection,1,.3,start=t[bi])
            put(32,ret-t[bi] if ret is not None else None,'return_not_observed')
        if len(cuts)==2:
            c2=cuts[1];put(33,primary['values'][28]);put(34,c2['values'][28]);put(35,t[c2['start']]-b)
            if v[j]>=primary['values'][6]:put(36,0.)
            else:
                rec=crossing(t,v,primary['values'][6],.3,start=b,end=t[c2['start']])
                put(36,rec-b if rec is not None else None,'recovery_before_second_cut_not_observed')
        physics_ok=disagreement<=.35 and fit_error<=.35 and np.all(pv[i:j+1]>=1)
        result['physics_status']='exploratory_position_spline' if physics_ok else 'position_speed_or_fit_quality_failure'
        if physics_ok:
            tang=np.sum(velocity*acceleration,axis=1)/np.maximum(pv,.01)
            normal=np.abs(velocity[:,0]*acceleration[:,1]-velocity[:,1]*acceleration[:,0])/np.maximum(pv,.01)
            curvature=normal/np.maximum(pv,.01)**2
            put(43,mean(t,tang,a,b));put(44,mean(t,normal,a,b))
            put(45,float(np.trapezoid(curvature[i:j+1]*pv[i:j+1],t[i:j+1])/np.trapezoid(pv[i:j+1],t[i:j+1])))
            if b+.5<=t[-1]:put(54,mean(t,pv*tang,b,b+.5))
            if b-a>=.8-1e-8 and j-i>=8:
                jerk=np.c_[sx(t,3),sy(t,3)]
                put(41,(b-a)**3/np.max(pv[i:j+1])**2*np.trapezoid(np.sum(jerk[i:j+1]**2,axis=1),t[i:j+1]))
            else:reason[INVENTORY[41]]='turn_too_short_for_jerk'
        else:
            for n in [41,43,44,45,54]:reason[INVENTORY[n]]='position_speed_or_fit_quality_failure'
    else:result['physics_status']='no_identified_cut'
    # Straight-task deviation; for cut routes use pre-turn stem only.
    if meta['drill_name'] in {'GO_ROUTE_RIGHT','GAUNTLET_DRILL'}:end=t[-1]
    elif cuts:end=t[cuts[0]['start']]
    else:end=None
    if end is not None and end-t[0]>=.8:
        anchor=xy[0];ref=np.array([np.interp(t[0]+.5,t,xy[:,k]) for k in [0,1]])-anchor
        if np.linalg.norm(ref)>=.3:
            ref/=np.linalg.norm(ref);perp=np.array([-ref[1],ref[0]])
            deviation=(xy-anchor)@perp
            put(38,np.sqrt(mean(t,deviation**2,t[0],end)))
        else:reason[INVENTORY[38]]='entry_direction_unstable'
    else:reason[INVENTORY[38]]='no_defined_straight_segment'
    m=meta['weight_kg'];h=meta['height_m']
    def value(n):return result[INVENTORY[n]]
    for n,source in [(49,6),(50,22),(51,48),(52,20),(53,44),(55,54)]:put(n,m*value(source),'missing_weight' if not np.isfinite(m) else reason[INVENTORY[source]])
    for n,source in [(56,27),(57,38)]:put(n,value(source)/h if np.isfinite(h) and h>0 else None,'missing_height' if not np.isfinite(h) else reason[INVENTORY[source]])
    return result,reason,dict(t=t,v=v,xy=xy,cuts=cuts)

def write_stage(name,frame):
    # Strict JSON stages feed the artifact-tool authoring step.
    records=json.loads(frame.to_json(orient='values',double_precision=12))
    (STAGE/f'{name}.json').write_text(json.dumps({'columns':list(frame.columns),'rows':records},allow_nan=False))

def main():
    players=pd.read_csv(DATA/'players.csv');players=players[players.nfl_position.eq('WR')]
    physical=pd.read_csv(DATA/'combine_results.csv')
    assert not physical.duplicated(['nfl_id','draft_year']).any()
    roster=players.merge(physical[['nfl_id','draft_year','combine_height','combine_weight','arm_length','wing_span','hand_size']],on=['nfl_id','draft_year'],how='left',validate='one_to_one').set_index('nfl_id')
    tracking=pd.read_csv(DATA/'combine_tracking.csv')
    tracking=tracking[tracking.entity_type.eq('PLAYER') & tracking.drill_type.eq('SKILL_DRILLS_WR') & tracking.nfl_id.isin(roster.index)]
    output=[];states=[];qa=[]
    for key,g in tracking.groupby(KEY,sort=True):
        pid=key[0];p=roster.loc[pid]
        meta=dict(zip(KEY,key));meta={k:int(v) if isinstance(v,np.integer) else v for k,v in meta.items()}
        meta.update(display_name=p.display_name,height_m=p.combine_height*.0254,weight_kg=p.combine_weight*.45359237,arm_length_in=p.arm_length,wing_span_in=p.wing_span,hand_size_in=p.hand_size)
        result,reason,debug=process(g,meta);output.append(result);states.append(reason)
        if debug is not None and sum(x['drill_name']==key[3] for x in qa)<2:qa.append(dict(**meta,**debug))
    df=pd.DataFrame(output)
    # Same-year exact-drill positional reference: each receiver contributes once.
    refs=df.groupby(['draft_year','drill_type','drill_name','nfl_id'],as_index=False).maximum_velocity_mps.median()
    refs=refs.groupby(['draft_year','drill_type','drill_name']).maximum_velocity_mps.agg(reference_players='count',positional_maximum_velocity_mps=lambda s:s.quantile(.75)).reset_index()
    refs['high_velocity_threshold_mps']=.85*refs.positional_maximum_velocity_mps
    refs['reference_status']=np.where(refs.reference_players>=10,'descriptive_full_cohort','fewer_than_10_receivers')
    refmap=refs.set_index(['draft_year','drill_type','drill_name']).to_dict('index')
    grouped={key:g for key,g in tracking.groupby(KEY,sort=True)}
    for ix,r in df.iterrows():
        reference=refmap[(r.draft_year,r.drill_type,r.drill_name)]
        df.loc[ix,'high_velocity_threshold_mps']=reference['high_velocity_threshold_mps'];df.loc[ix,'reference_players']=reference['reference_players']
        if reference['reference_players']<10:
            for n in [8,9,10]:states[ix][INVENTORY[n]]='reference_has_fewer_than_10_receivers'
            continue
        if r.segment_status!='active_recording_unreviewed':continue
        # Recreate speed/position grid identically without redoing cut detection.
        g=grouped[tuple(r[k] for k in KEY)].sort_values('time').drop_duplicates();tt=pd.to_datetime(g.time);tt=(tt-tt.iloc[0]).dt.total_seconds().to_numpy()
        t=np.linspace(r.segment_start_s,r.segment_end_s,int(r.active_frames));v=np.interp(t,tt,pd.Series(g.s.to_numpy()*.9144).rolling(5,center=True,min_periods=1).mean())
        xy=np.c_[np.interp(t,tt,g.x*.9144),np.interp(t,tt,g.y*.9144)]
        mask=(v[:-1]+v[1:])/2>=reference['high_velocity_threshold_mps']
        vals=exposure(t,v,xy,mask,.5)
        for n,value in zip([8,9,10],vals):df.loc[ix,INVENTORY[n]]=value;states[ix][INVENTORY[n]]='available'
    metadata=[c for c in df.columns if c not in FEATURES]
    df=df[metadata+FEATURES]
    missing=[]
    for ix,r in df.iterrows():
        for feature in FEATURES:
            if pd.isna(r[feature]):missing.append({**{k:r[k] for k in KEY},'feature':feature,'reason':states[ix][feature]})
    group=['nfl_id','draft_year','drill_type','drill_name']
    aggregation={c:'first' for c in ['display_name','height_m','weight_kg','arm_length_in','wing_span_in','hand_size_in']}
    aggregation.update({f:'median' for f in FEATURES})
    summary=df.groupby(group,as_index=False).agg(aggregation)
    counts=df.groupby(group)[FEATURES].count().add_suffix('__valid_attempts').reset_index()
    total=df.groupby(group).size().rename('recorded_attempts').reset_index()
    summary=summary.merge(total,on=group,validate='one_to_one').merge(counts,on=group,validate='one_to_one')
    summary['measurement_status']='unreviewed_automated_attempt_medians'
    dictionary=pd.DataFrame([{'feature_id':i+1,'group':a,'feature':b,'units':c,'definition':d,'summary':'Median of available attempts within receiver/year/exact drill; count in __valid_attempts column','quality_note':'Automated, unreviewed segments; cut/physics/smoothness values provisional'} for i,(a,b,c,d) in enumerate(ROWS)])
    coverage=[]
    for (year,drill),g in df.groupby(['draft_year','drill_name']):
        for i,feature in enumerate(FEATURES,1):coverage.append({'draft_year':year,'drill_name':drill,'feature_id':i,'feature':feature,'recorded_attempts':len(g),'available_attempts':int(g[feature].count()),'recorded_receivers':int(g.nfl_id.nunique()),'available_receivers':int(g.loc[g[feature].notna(),'nfl_id'].nunique())})
    tables={'receiver_route_attempt_features':df,'receiver_route_features':summary,'feature_dictionary':dictionary,'feature_coverage':pd.DataFrame(coverage),'missing_feature_reasons':pd.DataFrame(missing),'route_reference_thresholds':refs,'cut_landmarks':pd.DataFrame(LANDMARKS)}
    for name,frame in tables.items():write_stage(name,frame)
    checks={'receiver_count':int(df.nfl_id.nunique()),'attempt_rows':len(df),'receiver_drill_rows':len(summary),'feature_count':len(FEATURES),'drill_labels':sorted(df.drill_name.unique()),'segment_status':df.segment_status.value_counts().to_dict(),'cut_status':df.cut_status.value_counts().to_dict(),'physics_status':df.physics_status.value_counts().to_dict(),'features_with_any_values':int(df[FEATURES].notna().any().sum()),'feature_availability':{f:int(df[f].count()) for f in FEATURES},'sources':{n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in ['combine_tracking.csv','combine_results.csv','players.csv']}}
    assert not df.duplicated(KEY).any();assert not summary.duplicated(group).any()
    assert len(FEATURES)==57 and len(set(FEATURES))==57
    assert not np.isinf(df[FEATURES].to_numpy(float)).any()
    # Reconcile algebraic/physical relationships without asserting values imply talent.
    for lhs,rhs,factor in [('post_cut_acceleration_mps2','post_cut_speed_gain_mps',2)]:
        good=df[[lhs,rhs]].dropna();assert np.allclose(good[lhs],good[rhs]*factor)
    assert (df.high_velocity_duration_s.dropna()>=0).all()
    assert (df.high_velocity_duration_s.fillna(0)<=df.segment_duration_s.fillna(0)+1e-6).all()
    assert (df.high_velocity_distance_m.fillna(0)<=df.segment_distance_m.fillna(0)+1e-6).all()
    for f in ['high_velocity_effort_count','acceleration_effort_count','deceleration_effort_count','directional_correction_count']:
        assert np.allclose(df[f].dropna(),np.round(df[f].dropna()))
    (ROOT/'checks.json').write_text(json.dumps(checks,indent=2))
    import pickle
    with (STAGE/'qa.pkl').open('wb') as f:pickle.dump(qa,f)
    print(json.dumps({k:v for k,v in checks.items() if k not in ['feature_availability','sources']},indent=2))

if __name__=='__main__':main()
