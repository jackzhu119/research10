"""S270. Endpoints and actual changes are distinct after aborted returns."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from kinematic_sample import axis,SIGNS
from kinematic_design import ROOT

def all_changes(v):
    # Include a transient excursion from and back to the same grid state.
    valid=np.vstack([np.zeros((1,2)),175*SIGNS,350*SIGNS])
    same=np.all(v[1:]==v[:-1],axis=1)
    a=np.flatnonzero(~same&np.r_[True,same[:-1]])
    b=np.flatnonzero(~same&np.r_[same[1:],True])+1
    i=a[np.any((v[a,None]==valid).all(2),1)]
    j=b[np.any((v[b,None]==valid).all(2),1)]
    assert len(i)==len(j) and np.all(i<j) and np.all(j[:-1]<=i[1:])
    return i+1,j

def checks(base,pid):
    d=base/'s270';z=pd.read_csv(d/f'p{pid:03}.csv')
    f=np.load(base/'s270state'/f'p{pid:03}.npz')
    x=f['external'][:,5:];bounds=f['bounds']
    assert np.isfinite(x).all()
    a=[];b=[]
    for k,(l,r)in enumerate(zip(bounds[:-1],bounds[1:])):
        i,j=all_changes(x[l:r])
        assert np.sum(z.block==k)==len(i)
        a.extend(l+i);b.extend(l+j)
    i=np.array(a);j=np.array(b)
    sel=z.matched
    np.testing.assert_array_equal(z.departure[sel],i[sel])
    np.testing.assert_array_equal(z.arrival[sel],j[sel])
    start=x[i-1];stop=x[j]
    expected=np.where((z.inward==1).to_numpy()[:,None],-start,stop)
    z['loop']=np.all(start==stop,axis=1)
    np.testing.assert_array_equal(z.loop,~sel)
    z['start_all']=i;z['stop_all']=j;z['lag_all']=i-z.cue
    z['endpoint_all']=axis(expected)
    z['distance_all']=np.max(np.abs(expected),axis=1)
    z['distance_ok']=z.distance_all==175*(z.far+1)
    z['started_off_center']=(z.inward==0)&np.any(start!=0,axis=1)
    z['after_timeout']=(z.inward==0)&z.inward.shift(1).eq(0)&z.timeout.shift(1).eq(True)&(z.block==z.block.shift(1))
    z['raw_change']=axis(stop-start)
    z['change_ok']=z.raw_change==z.dir
    z['gap_early']=(i<z.cue-50)
    z['energy_pre']=np.where(z.inward==0,np.abs(start).sum(1),np.abs(stop).sum(1))
    return z

def summarize(t,w,out):
    rows=[];clock=[];follow=[]
    for cohort,F in [('pilot',t.person==1),('held',t.person>1),('all',t.person>0)]:
        y=t[F].copy()
        h=w[w.person.isin(y.person)]
        for leg,key in [('out',y.inward==0),('return',y.inward==1),('both',y.person>0)]:
            b=y[key]
            lag=b.loc[b.matched,'lag']*2
            clock.append(dict(cohort=cohort,leg=leg,people=b.person.nunique(),events=len(b),
                original=b.matched.sum(),loops=b.loop.sum(),lag_ms_min=lag.min(),lag_ms_max=lag.max(),
                median=lag.median(),median_abs=lag.abs().median(),p95_abs=lag.abs().quantile(.95),
                p99_abs=lag.abs().quantile(.99),early100=b.cue_early.sum(),all_early100=b.gap_early.sum(),
                centered_pre=b.centered_pre.sum(),constant_pre=b.constant_pre.sum(),
                early_whole=(b.lag< -375).sum(),valid=b.valid.sum()))
            for subset,mask in [('all',b.person>0),('positive',b.feedback==1),('negative',b.feedback==-1),
                       ('timeout',b.feedback==0),('valid',b.valid),('centered',~b.noncenter&b.matched),
                       ('centered_valid',~b.noncenter&b.matched&b.valid),('after_timeout',b.after_timeout)]:
                v=b[mask]
                if v.empty:continue
                row=dict(cohort=cohort,leg=leg,subset=subset,n=len(v),people=v.person.nunique(),matched=v.matched.sum(),
                    primary_endpoint=(v.axis_expected==v.dir).sum(),distance=((v.distance_grid==175*(1+v.far))&v.matched).sum(),
                    supplemented=(v.endpoint_all==v.dir).sum(),supplemented_distance=v.distance_ok.sum(),
                    observed_net=(v.raw_change==v.dir).sum(),undecided_net=(v.raw_change==0).sum(),
                    nominal=(v.nominal_target==v.dir).sum(),nominal_undecided=(v.nominal_target==0).sum(),
                    motion=(v.cam_axis==v.dir).sum(),motion_undecided=(v.cam_axis==0).sum(),
                    motion_shifted=(v.cam_shifted==v.dir).sum(),motion_shifted_undecided=(v.cam_shifted==0).sum())
                rows.append(row)
        x=y[y.inward==0]
        for (prev,actual),u in x.groupby(['after_timeout','started_off_center']):
            follow.append(dict(cohort=cohort,after_timeout=prev,off_center=actual,n=len(u),loop=u.loop.sum(),
                  positive=(u.feedback==1).sum(),timeout=u.timeout.sum(),camera_match=(u.cam_axis==u.dir).sum(),
                  nonzero_net=(u.raw_change>0).sum(),net_match=u.change_ok.sum()))
    z=pd.DataFrame(rows);q=pd.DataFrame(clock);p=pd.DataFrame(follow)
    z.to_csv(out/'agreement.csv',index=False);q.to_csv(out/'clocks.csv',index=False);p.to_csv(out/'timeout.csv',index=False)
    t.groupby(['inward','dir','endpoint_all','distance_ok']).size().rename('n').to_csv(out/'axis.csv')
    c=t.assign(hit=(t.cam_axis==t.dir),target=(t.axis_expected==t.dir))
    per=c.groupby('person').agg(person_legs=('dir','size'),matched=('matched','sum'),hit=('hit','sum'),
       endpoint=('target','sum'),early=('cue_early','sum'),clock_median=('lag',lambda s:np.nanmedian(abs(s))*2))
    per['hit_rate']=per.hit/per.person_legs
    per['endpoint_rate']=per.endpoint/per.matched
    per.agg(['mean','median','min','max']).rename_axis('stat').to_csv(out/'participants.csv')
    print(z[(z.leg=='both')&(z.subset=='all')].T.to_string())
    print(q[q.cohort!='pilot'].round(4).to_string(index=False));print(p.to_string(index=False))
    print(w[['strokes','matched','zero_moves','ambiguous']].sum())
def main(base):
    out=ROOT/'results/S270';out.mkdir(exist_ok=True)
    d=base/'s270check';d.mkdir(exist_ok=True)
    t=pd.concat([checks(base,pid)for pid in range(1,21)],ignore_index=True)
    old=pd.read_csv(base/'s268/legs.csv');assert len(t)==19157
    for name in set(t)&set(old):np.testing.assert_array_equal(t[name],old[name])
    w=pd.concat([pd.read_csv(base/f's270/p{pid:03}_clock.csv').assign(person=pid)for pid in range(1,21)])
    assert len(w)==200 and not w.ambiguous.any()
    t.to_csv(d/'links.csv',index=False)
    summarize(t,w,out)
if __name__=='__main__':main(Path(sys.argv[1]))
