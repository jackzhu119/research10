"""S224-225. Match clocks via conserved values. No direction or label in matching."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from iackd_clock import KEY, ROOT, FS, paths

def reciprocal(x,y):
    """Mutual unique nearest indices for finite values on one clock, -1 if unresolved."""
    x,y=map(lambda a:np.asarray(a,dtype=float),(x,y))
    if x.ndim!=1 or y.ndim!=1 or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid time')
    if not len(x) or not len(y):return np.full(len(x),-1,int)
    return mutual(-np.abs(x[:,None]-y))

def mutual(score):
    i=np.arange(len(score));j=score.argmax(axis=1)
    best=score[i,j]
    return np.where(((score==best[:,None]).sum(axis=1)==1)&(score[:,j].max(axis=0)==best)&
           ((score[:,j]==best).sum(axis=0)==1)&np.isfinite(best),j,-1)

def read(base):
    return [pd.read_csv(base/'s224'/(s+'.csv'),float_precision='round_trip')for s in ('summary','events','motion','raw')]

def anchors(ball,x):
    """Exact unique match at source precision after removing both signs."""
    b=(np.abs(ball)/4.8).astype(np.float32)
    z=np.abs(x).astype(np.float32)
    idx=z.argsort();a=z[idx]
    if not len(a):return np.full(len(b),-1,int)
    left=np.searchsorted(a,b);right=np.searchsorted(a,b,side='right')
    return np.where((right==left+1)&(np.abs(ball)<960)&(b>0),idx[left.clip(max=len(a)-1)],-1)

def frame_link(base,k,r):
    _,b,_,_=paths(base/'phase',*k)
    def load(key,columns):return pd.read_csv(str(b)+'_'+key+'.tsv',sep='\t',usecols=columns,float_precision='round_trip')
    s=load('ball',['time','ball_x_pix','trial']);l=load('leap',['time','x_mm'])
    x=l.x_mm.to_numpy();t=l.time.to_numpy();y=s.ball_x_pix.to_numpy();z=s.time.to_numpy()
    assert np.all(np.diff(t)>0) and np.isfinite(x).all()
    f=anchors(y,x);j=f>=0;trial=s.trial.to_numpy()
    half=len(r)//2
    cal=trial<half
    if not np.any(cal&j):raise ValueError(('No anchors',k))
    offset=np.median(t[f[cal&j]]-z[cal&j])
    resid=t[f]-z-offset
    out=r.copy()
    out['offset']=offset;out['half']=np.where(out.trial<half,'fit','held')
    out['pilot']=k[0]==1 and k[2]<=2
    end=out.touch.fillna(out['last']).to_numpy()
    for name,a,slope in [('naive',0.,1.),('example',3.040141,.999999894),('auto',offset,1.)]:
        def sample(times):return np.interp(a+times*slope,t,x,left=np.nan,right=np.nan)
        out[name]=sample(end)-sample(out.start.values)
    freq=lambda mask:np.bincount(trial[mask],minlength=len(out))
    out['opportunity']=freq((np.abs(y)<960)&(y!=0))
    out['anchors']=freq(j)
    out['frame']=freq(j&(np.abs(resid)<=1/60))
    out['anchor_sign']=freq(j&(np.sign(x[f]*y)==out.rc.to_numpy()[trial]))
    out['unique_median_s']=pd.Series(np.where(j,resid,np.nan)).groupby(trial).median().values
    out['reversed']=freq(j&(f<np.maximum.accumulate(f)))
    sums=[]
    for name,mask in [('fit',cal),('held',~cal)]:
        a=np.abs(resid[j&mask])*1000
        sums.append(dict(**dict(zip(KEY,k)),pilot=out.pilot.iloc[0],half=name,offset=offset,
               median_ms=np.median(a),p99_ms=np.quantile(a,.99),max_ms=np.max(a),anchor_count=len(a)))
    return out,pd.DataFrame(sums)

def trial_link(e,m,r):
    t=m.merge(r.rename(columns={'trial':'lm_trial'}),on=KEY+['lm_trial'],validate='one_to_one',how='left')
    assert t.rs.notna().all()
    t['t14']=(t.start+t.start_res_ms/1000-t.a)/t.b
    t['pred_tick']=(t.t14-.01)*FS
    t['event']=reciprocal(t.pred_tick,e.tick)
    u=t.merge(e,how='left',on=KEY+['event'],validate='many_to_one')
    assert not u[u.tick.notna()].tick.duplicated().any()
    # The inverse is on the integer acquisition lattice. Verify before rounding.
    np.testing.assert_allclose(u.pred_tick,np.rint(u.pred_tick),atol=1e-7,rtol=0)
    u['tick_error']=np.rint(u.pred_tick)-u.tick
    u['linked']=u.tick_error.abs()<=FS/100
    u['end_error_ms']=(u.end-u.tick)*1000/FS-u.t1
    return u

def count224(d,e,m,r,out):
    q=[]
    def row(name,z,total=None):
        q.append(dict(check=name,positive=int(np.sum(z)),total=len(z) if total is None else int(total)))
    assert len(e)==7032 and len(m)==6720 and len(r)==7040 and len(d)==128
    for k in ('premove','execution','hit'):
        row(k+'_matched_position',d[k+'_ticks'],d[k].sum())
        row(k+'_one_compatible_code',d[k+'_single_code'])
    row('execution_has_previous_prepare',e.npre==1)
    row('execution_has_one_distinct_hit',e.distinct==1)
    row('execution_multiple_hit_rows',e.nend>1)
    row('execution_reported_hit',e.hit==1)
    row('execution_positive_duration',e.dt>0)
    row('execution_exact_duration',e.end-e.tick==e.dt)
    row('execution_has_target',e.target.notna())
    row('behavior_monotone_time',d.eval('timerev==0 & same_t==0 & ballrev==0 & idrev==0'))
    row('behavior_unique_state',r.states==1)
    row('behavior_hit',r.r_hit)
    row('behavior_target_displacement',np.sign(r.rball)==r.rs)
    row('naive_unaligned_hand_displacement',np.sign(r.rpalm)==r.rs*r.rc)
    row('derivative_positive_coverage',m['cov']>=.75)
    row('derivative_readme_residual_30ms',m.start_res_ms.abs()<=30)
    row('derivative_target_displacement',m.ds==np.sign(m.db))
    row('derivative_palm_displacement',m.ds*m.dc==np.sign(m.dx))
    u=m.merge(r.rename(columns={'trial':'lm_trial'}),on=KEY+['lm_trial'],validate='one_to_one')
    row('derivative_link_raw_by_lm_trial',(u.rs==u.ds)&(u.rc==u.dc))
    row('derivative_link_raw_hit',u.r_hit)
    row('derivative_lm_ordinal_eeg_idx',m.eeg_seg_idx==m.lm_trial+1)
    row('has_two_sides_and_colors_per_session',r.groupby(KEY).apply(lambda v:len(v.groupby(['rs','rc']))==4,include_groups=False))
    row('has_two_sides_and_colors_per_person_hand',u.groupby(KEY[:2]).apply(lambda v:len(v.groupby(['ds','dc']))==4,include_groups=False))
    groups=[]
    for t,i,a,b,name in [(r,'trial','rs','rc','raw'),(e,'event','target','color','tsv_ordinal'),(m,'lm_trial','ds','dc','derivative_by_raw_trial')]:
        z=t.assign(group=t[i]//4,cell=t[a]+2*t[b])
        h=z.groupby(KEY+['group']).cell.agg(['size','count','nunique'])
        u=z.groupby(KEY+['cell']).size()
        groups.append(dict(stream=name,slots=len(z),possible_groups=len(r)//4,represented=len(h),four_rows=(h['size']==4).sum(),
              complete_labels=(h['count']==4).sum(),permutations=(h['nunique']==4).sum(),
              trial_cell_pairs=len(u),min_nonempty_cell=u.min(),max_cell=u.max()))
    pd.DataFrame(q).to_csv(out/'clock.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'balance.csv',index=False)
    d.groupby(['premove_code','execution_code','hit_code','hit_ties']).agg(runs=('run','size'),events=('execution','sum'),
              hit_times=('hit_unique','sum')).to_csv(out/'marker_maps.csv')
    outliers=e[e.pre>=0].eval('tick-pre')
    gaps=e[(e.end>=0)&(e.next>=0)].eval('next-end')
    sizes={'raw_ball_rows':d.frames.sum(),'raw_hand_rows':d.leap.sum(),'raw_eeg_ticks':d.samples.sum(),'bids_annotations':d.rows.sum()}
    pd.DataFrame([sizes]).to_csv(out/'sizes.csv',index=False)
    pd.DataFrame({'prepare_samples':outliers.describe(),'pause_samples':gaps.describe(),'start_res_ms':m.start_res_ms.describe(),
          'duration_to_hit':(r.touch-r.start).describe(),'hold':(r['last']-r.touch).describe()}).to_csv(out/'times.csv')

def classify(t):
    return dict(attempts=len(t),identity=t.tick.notna().sum(),labeled=t.target.notna().sum(),correct_side=(t.target==t.ds).sum(),
           correct_color=(t.color==t.dc).sum(),correct_palm=(t.target*t.color==t.ds*t.dc).sum(),
           correct_pair=((t.target==t.ds)&(t.color==t.dc)).sum(),
           whole_sessions=(t.assign(ok=(t.target==t.ds)&(t.color==t.dc)).groupby(KEY).ok.all()).sum(),
           sessions=t.groupby(KEY).ngroups,exact_duration=(t.tick+t.dt==t.end).sum(),
           duration_support=(t.dt.gt(0)&((t.dt*1000/FS-t.t1).abs()<=10)).sum())

def aggregate(base):
    d,e,m,r=read(base)
    out=ROOT/'results/S224';out.mkdir(parents=True,exist_ok=True)
    count224(d,e,m,r,out)
    out=ROOT/'results/S225';out.mkdir(parents=True,exist_ok=True)
    private=base/'s225';private.mkdir(exist_ok=True)
    ge=e.groupby(KEY);gm=m.groupby(KEY)
    chunks=[];per_run=[];links=[]
    for k,g in r.groupby(KEY):
        z,a=frame_link(base,k,g.sort_values('trial'))
        chunks.append(z);per_run.append(a)
        links.append(trial_link(ge.get_group(k),gm.get_group(k),g))
    t=pd.concat(chunks,ignore_index=True);w=pd.concat(per_run,ignore_index=True);v=pd.concat(links,ignore_index=True)
    for name,z in [('frames',t),('runs',w),('links',v)]:z.to_csv(private/(name+'.csv'),index=False)
    rows=[]
    for group,keep in [('all',True),('exclude_pilot',False)]:
        for half in ['fit','held']:
            a=t[(keep|~t.pilot)&(t.half==half)]
            b=w[(keep|~w.pilot)&(w.half==half)]
            z={k:a[k].sum()for k in ('n_frames','opportunity','anchors','frame','anchor_sign','reversed')}
            rows.append(dict(group=group,half=half,runs=len(b),trials=len(a),hits=a.r_hit.sum(),**z,any_anchor=a.anchors.gt(0).sum(),
                   any_in_one_frame=a.frame.gt(0).sum(),offset_min=b.offset.min(),offset_max=b.offset.max(),
                   median_run_median_ms=b.median_ms.median(),worst_run_median_ms=b.median_ms.max(),worst_run_p99_ms=b.p99_ms.max(),
                   **{k+'_correct':(np.sign(a[k])==a.rs*a.rc).sum() for k in ('naive','example','auto')},
                   **{k+'_available':a[k].notna().sum() for k in ('naive','example','auto')}))
    pd.DataFrame(rows).to_csv(out/'hand_clock.csv',index=False)
    matches=[]
    for i in ['segment','eeg_seg_idx','lm_trial']:
        z=m.assign(event=m[i]-int(i=='eeg_seg_idx')).merge(e,how='left',on=KEY+['event'],validate='one_to_one')
        matches.append(dict(link=i,**classify(z)))
    for name,z in [('mutual',v),('within_10ms',v[v.linked]),('within_1_sample',v[v.tick_error.abs()<=1])]:
        matches.append(dict(link=name,**classify(z)))
    pd.DataFrame(matches).to_csv(out/'link.csv',index=False)
    pd.DataFrame(dict(abs_tick_error=v.tick_error.abs().describe(),abs_endpoint_ms=v[v.end>=0].end_error_ms.abs().describe(),
                abs_start_residual_ms=v.start_res_ms.abs().describe())).to_csv(out/'precision.csv')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(matches).to_string(index=False))
    print(pd.read_csv(out/'precision.csv').round(4))
if __name__=='__main__':aggregate(Path(sys.argv[1]))
