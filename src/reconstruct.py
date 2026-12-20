"""Frozen S21 estimates. Within-trial alignment is not an out-of-sample forecast."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from rekernel import windows,components,read,centered,verify
from null_projection import split
from stats_common import describe,holm
from stieger_eeg import digest
FIRST=-96
LAST=151
def cache_record(base,p,v):
    k,w,z=read(base,p,v)
    f=base/'spectral'/f'V{v:02d}/S{p:02d}.npz'
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():
        with np.load(f) as a:
            assert a['first']==FIRST and a['last']==LAST
            np.testing.assert_array_equal(k,a['keys'])
            q=a['power']
    else:
        q=windows(k,w,1,FIRST,LAST)
        np.savez_compressed(f,keys=k,power=q,first=FIRST,last=LAST)
    nsteps=np.minimum(k[:,6]//40,LAST)
    possible=np.arange(FIRST,LAST+1)[None,:]<=nsteps[:,None]
    assert not np.any(np.isfinite(q[~possible]))
    return k,q,z

def reverse(x,m):
    # Reverse values within the paired support, not across a missing position.
    a=np.zeros_like(x)
    for j in np.flatnonzero(m.any(1)):
        a[j,m[j]]=x[j,m[j]][::-1]
    return a
def measurements(k,q,z,axis):
    d=int(axis=='y')
    step=np.arange(1,LAST+1)
    x=components(q,'amplitude')
    s=x[:,step-FIRST,d]
    earlier=x[:,step-FIRST-10,d]
    other=x[:,step-FIRST,1-d]
    vel=np.diff(z[:,:,d],axis=1)*4095
    assert vel.shape==s.shape
    active=(k[:,1]==3)|(k[:,1]==1+d)
    common=active[:,None]&np.isfinite(s)&np.isfinite(vel)&np.isfinite(earlier)&np.isfinite(other)
    pos=z[:,:,d]*4095
    integer=abs(pos-np.rint(pos))<1e-6
    integer[:,0]=True
    rem=k[:,6,None]//40-step[None,:]
    views={'all':common,'1d':common&(k[:,1,None]!=3),'2d':common&(k[:,1,None]==3),
           'unmarked':common&(k[:,7,None]==0),'first_second':common&(step<=25),
           'last_second':common&(rem<25),'after_first_second':common&(step>25),
           'integer':common&integer[:,1:]&integer[:,:-1]}
    rows=[]
    for key,m in views.items():
        m=m&(m.sum(1)>1)[:,None]
        y=centered(vel,m)
        row={'subset':key,'updates':int(m.sum()),'trials':int(m.any(1).sum()),'Y2':np.sum(y*y)}
        for name,a in [('aligned',s),('earlier',earlier),('other',other),('reverse',reverse(s,m))]:
            u=centered(a,m)
            row[name+'_X2']=np.sum(u*u)
            row[name+'_XY']=np.sum(u*y)
        rows.append(row)
    return rows
def summarize(stats,out):
    results=[];counts=[]
    for name,h in [('pooled',stats),('v6',stats[stats.visit==6]),('v7',stats[stats.visit==7])]:
        for (ax,view),g in h.groupby(['axis','subset']):
            p=g.groupby('person').sum(numeric_only=True)
            counts.append(dict(visits=name,axis=ax,subset=view,people=len(p),trials=p.trials.sum(),updates=p.updates.sum()))
            assert len(p)==41
            r={a:p[a+'_XY']/np.sqrt(p.Y2*p[a+'_X2']) for a in ('aligned','other','earlier','reverse')}
            r['represented']=r['aligned']**2
            for k in ['other','earlier','reverse']:r['delta_'+k]=r['aligned']-r[k]
            for metric,x in r.items():
                main=name=='pooled' and view=='all' and metric.startswith('delta')
                assert np.isfinite(x).all()
                results.append(dict(visits=name,axis=ax,subset=view,metric=metric,primary=main,
                                    minimum=x.min(),maximum=x.max(),**describe(x)))
    est=pd.DataFrame(results)
    assert est.primary.sum()==6
    est.loc[est.primary,'holm']=holm(est.loc[est.primary,'p'])
    est.to_csv(out/'validation.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'support.csv',index=False)
    print(est[(est.visits=='pooled')&(est.subset=='all')][['axis','metric','estimate','lo','hi','minimum','maximum','holm']].round(5).to_string(index=False))
def main(base,out):
    verify();a=[]
    subjects=split()[1]
    for v in (6,7):
        for p in subjects:
            k,q,z=cache_record(base,p,v)
            for axis in 'xy':
                a.extend(dict(visit=v,person=p,axis=axis,**r) for r in measurements(k,q,z,axis))
    summarize(pd.DataFrame(a),out)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
