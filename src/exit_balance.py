"""Local changes in measured states versus incoming and retiring samples."""
from pathlib import Path
import sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from repr_blocks import READERS,old
from clock_exit import models
from state_change import rankcor
from stats_common import describe,holm
from continuous_clock import signflip

@lru_cache(maxsize=2)
def knots(base,p,v):
    with np.load(base/f'knots/V{v:02d}/S{p:02d}.npz') as f:
        return f['keys'],(f['points']-.5)*4095

def paths(base,b,through_stop=False):
    if b.dataset=='Stieger':
        k,q=knots(base,b.person,b.visit)
        code=['LR','UD','2D'].index(b.axis)+1
        idx=np.flatnonzero(k[:,1]==code)
        starts=np.split(np.unique(k[idx,2]),2)[b.group-1]
        ix=np.flatnonzero(np.isin(k[:,2],starts))
        assert np.array_equal(k[ix,6],b.n*40)
        assert np.array_equal(k[ix,4]-(2 if code==2 else 0),b.command)
        assert np.array_equal(k[ix,2]-starts[0]+1,b.run)
        z=q[ix]
        j=[0,1] if code==3 else [code-1]
        return [p[:n+int(through_stop),j] for p,n in zip(z,b.n,strict=True)]
    assert b.dataset=='Wang'
    t=old('Wang')
    g=t[t.person.eq(b.person)&t.visit.eq(b.visit)&t.axis.eq(b.axis)].sort_values('run')
    out=[]
    for r in g.iloc[3*b.group-3:3*b.group].itertuples():
        name=Path(r.source).with_suffix('.npz').name
        with np.load(base/'wang'/name) as f:
            n=f['duration']//40
            for i,(h,p) in enumerate(zip(n,f['xy'],strict=True)):
                if (b.person,b.visit,b.axis,r.run,i)==(2,4,'2D',1,0):continue
                assert h==b.n[len(out)] and f['command'][i]==b.command[len(out)]
                out.append(np.vstack([np.zeros((1,p.shape[-1])),p[:h-1]]))
    assert len(out)==len(b.run)
    return out

def canonical(b):
    rep='mean_amplitude'
    if b.axis=='LR':rep='linear_power' if b.dataset=='Wang' else 'linear_amplitude'
    w=b.dataset=='Wang'
    m=250 if b.dim==2 and w else 750
    route='H' if b.dim==1 else 'HV' if w else 'HH'
    return rep,('fresh' if w else 'carry',route,m)

def state(x,path,missing):
    y=np.diff(path[3:],axis=0)
    z=x[3-missing:len(x)-1]
    if len(x)<=3-missing:z=x[:0]
    assert y.shape==z.shape
    out=np.full((3,x.shape[1]),np.nan)
    for j in range(x.shape[1]):
        keep=np.isfinite(y[:,j])
        if keep.sum()<5:continue
        v=y[keep,j];u=z[keep,j]
        dx=u-u.mean();dot=dx@dx
        if not dot>0:continue
        g=(dx@(v-v.mean()))/dot
        if g>0:
            out[:,j]=g,u.mean()-v.mean()/g,np.sqrt(((v-v.mean()-dx*g)**2).mean())
    return out

def measure(base,b):
    rep,(init,route,m)=canonical(b)
    a=b.project(rep)
    path=paths(base,b)
    pilot=np.concatenate([z for z,r in zip(a.x,a.run,strict=True) if r==1])
    mu=pilot.mean(0);sd=pilot.std(0)
    assert np.all(sd>0)
    xs=[(z-mu)/sd for z in a.x]
    g,z,e=np.stack([state(x,y,a.missing) for x,y in zip(xs,path,strict=True)]).transpose(1,0,2)
    fit=np.full_like(g,np.nan);model_zero=fit.copy()
    for run in [2,3]:
        ix,mom=models(a,{'canonical':(init,route,m)},run)
        raw=mom['canonical']
        fit[ix]=np.sqrt(raw[...,1]-raw[...,0]**2)/sd
        model_zero[ix]=(raw[...,0]-mu)/sd
    native=[np.vstack([np.full((min(a.missing,n),a.dim),np.nan),x]) for n,x in zip(a.n,xs,strict=True)]
    assert np.array_equal(a.n,list(map(len,native)))
    return route,m,native,g,z,e,fit,model_zero

def moments(x):
    seen=x[np.isfinite(x)]
    if not len(seen):return np.array([np.nan,np.nan])
    return np.array([seen.mean(),np.mean(seen**2)])

def contributions(prev,now,m):
    """Ages count every native step within the exact prompt history."""
    n=len(now)
    if not (len(prev)>=m+n and 0<n<m):return
    j=len(prev)-m
    new=moments(now)
    regions=[prev[j:j+n],prev[j-n:j],prev[j-1:j+n-1],prev[j+1:j+n+1]]
    before=np.stack([moments(z) for z in regions])
    out=(new-before)*(n/(2*m))
    if np.isfinite(out).all():return out

def participant(job):
    base,ds,p=job
    blocks=[];cal={}
    for b in READERS[ds](base,p):
        route,m,x,g,z,rms,fit,zero=measure(base,b)
        axes=['2X','2Y'] if b.dim==2 else [b.axis]
        for j,ax in enumerate(axes):
            cal.setdefault(ax,[]).extend((g*fit)[b.run==2,j].tolist())
        blocks.append((b.run,b.command,axes,route,m,x,g,z,rms,fit,zero))
    scale={k:np.nanmedian(v) for k,v in cal.items()}
    assert np.all(np.isfinite(list(scale.values())))
    levels=[];pairs=[]
    for run,y,axes,route,m,x,g,z,rms,fit,zero in blocks:
        for j,ax in enumerate(axes):
            tag=dict(dataset=ds,person=p,axis=ax)
            alpha=scale[ax]
            mask=run==3
            for i in np.flatnonzero(mask):
                levels.append(dict(**tag,alpha=alpha,rms=rms[i,j],observed=g[i,j]*fit[i,j],
                             error=abs(z[i,j]-zero[i,j])))
            history={i:np.empty(0) for i in (1,2,3,4)}
            for i,cmd in enumerate(y):
                if ds=='Wang' and i>0 and run[i]!=run[i-1]:
                    history={k:np.empty(0) for k in history}
                raw=x[i][:,j]
                if run[i]==3 and i+1<len(y):
                    active=(cmd<=2)==(route[j]=='H')
                    pred=contributions(history[cmd],raw,m)
                    ok=np.isfinite(g[i:i+2,j]).all()
                    row=dict(**tag,active=active,length=len(raw),history=len(history[cmd]),
                             has_prior=len(history[cmd])>=m+len(raw),segments=pred is not None,measured=ok)
                    if ok and pred is not None:
                        a=z[i:i+2,j];s=alpha/g[i:i+2,j]
                        truth=np.diff(np.column_stack([a,a*a+s*s]),axis=0)[0]
                        for k,name in enumerate(['first','second']):
                            row[name]=truth[k]
                            for h,model in enumerate(['retire','older','minus','plus']):
                                row[name+'_'+model]=pred[h,k]
                    pairs.append(row)
                history[cmd]=np.r_[history[cmd],raw]
    return pd.DataFrame(levels),pd.DataFrame(pairs)

def summarize(levels,q):
    coverage=[];stats=[];effects=[];diagnostics=[]
    keys=['dataset','axis']
    for (ds,ax),s in levels.groupby(keys):
        m=s.groupby('person')[['rms','alpha','observed','error']].median()
        diagnostics.append(dict(dataset=ds,axis=ax,people=len(m),events=len(s),measured=s.rms.notna().sum(),
                   **m.mean().to_dict()))
    for (ds,ax,active),d in q.groupby(keys+['active']):
        key=dict(dataset=ds,axis=ax,active=active)
        support=d[d.segments&d.measured]
        coverage.append(dict(**key,adjacent=len(d),older_available=d.has_prior.sum(),inputs=d.segments.sum(),
               measured=d.measured.sum(),common=len(support),people=support.person.nunique()))
        if support.person.nunique()<2:continue
        assert np.isfinite(support[['first','second']]).all().all()
        for kind in ['first','second']:
            values=[]
            for p,a in support.groupby('person'):
                y=a[kind].to_numpy()
                target=a[kind+'_retire'].to_numpy()
                for method in ['retire','older','minus','plus','unchanged']:
                    x=np.zeros_like(y) if method=='unchanged' else a[kind+'_'+method].to_numpy()
                    err=abs(y-x)
                    # The absolute loss difference is Lipschitz in its predictor.
                    change=err-abs(y-target)
                    assert (abs(change)<=abs(x-target)+1.e-9+1.e-13*abs(y)).all()
                    values.append(dict(person=p,method=method,median_abs=np.median(err),reduction=change.mean(),
                            wins=np.mean(change>0)+.5*np.mean(change==0),rho=rankcor(x,y) if method!='unchanged' else np.nan))
            summary=pd.DataFrame(values)
            for name,a in summary.groupby('method'):
                tag=dict(**key,moment=kind,method=name)
                stats.append(dict(**tag,n=len(a),pairs=len(support),**a[['median_abs','rho','wins','reduction']].mean().to_dict()))
                if name=='retire':continue
                s=describe(a.reduction)
                effects.append(dict(**tag,primary=active and kind=='first' and name=='older',
                      test_p=signflip(a.reduction) if ds=='Wang' else s['p'],**s))
    e=pd.DataFrame(effects)
    assert e.primary.sum()<=8
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'test_p'])
    return dict(levels=pd.DataFrame(diagnostics),coverage=pd.DataFrame(coverage),scores=pd.DataFrame(stats),tests=e)

def run(base,dest,n):
    inputs=[(base,ds,p) for ds,m in [('Stieger',62),('Wang',8)] for p in range(1,m+1)]
    with ProcessPoolExecutor(max_workers=n) as pool:ans=list(pool.map(participant,inputs))
    levels,q=(pd.concat(g,ignore_index=True) for g in zip(*ans,strict=True))
    out=summarize(levels,q)
    dest.mkdir(exist_ok=True,parents=True)
    for key,d in out.items():d.to_csv(dest/(key+'.csv'),index=False)
    print(out['levels'].round(5).to_string(index=False))
    print(out['coverage'].to_string(index=False))
    print(out['scores'].query("method=='retire' and active").round(6).to_string(index=False))
    print(out['tests'].query('primary')[['dataset','axis','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
    print(out['scores'].query("moment=='first' and active").pivot(index=['dataset','axis'],columns='method',values='reduction').round(7).to_string())

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
