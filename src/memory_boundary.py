"""Past-only local differences across the retention boundary and their physical controls."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from exit_balance import paths,canonical
from repr_blocks import READERS,jobs
from clock_exit import models
from continuous_clock import signflip
from stats_common import describe,holm

def law(b):
    name,rule=canonical(b)
    if b.dataset=='Forenzo' and b.dim==2:rule=('carry','HV',750)
    return name,rule

def contrast(x,m):
    h=m//6
    if len(x)<m+2*h:return
    start=len(x)-m-2*h
    z=x[start:start+4*h].reshape(4,h)
    if not np.all(np.isfinite(z).any(axis=1)):return
    s=np.nanstd(z)
    if not s>0:return
    a,b,c,d=np.nanmean(z,axis=1)/s
    raw=b-c;placebo=.5*(a-b+c-d)
    mech=(np.nanmean(z)-np.nanmean(x[-m:]))/s
    return np.array([raw-placebo,raw,placebo,mech])

def boundary(a,rule):
    init,route,m=rule
    result=np.full((len(a.n),a.dim,2,4),np.nan)
    counts=np.zeros(result.shape[:-1],int)
    h={}
    for i,(run,cmd,n,raw) in enumerate(zip(a.run,a.command,a.n,a.x,strict=True)):
        if i==0 or (init=='fresh' and run!=a.run[i-1]):h={k:np.empty((0,a.dim)) for k in range(1,1+2*a.dim)}
        if run>1:
            for axis in range(a.dim):
                for control in range(a.dim):
                    which=(route[axis]=='V')^bool(control)
                    values=[contrast(h[k][:,axis],m) for k in (1+2*which,2+2*which)]
                    valid=[v for v in values if v is not None]
                    if valid:
                        result[i,axis,control]=np.mean(valid,axis=0)
                        counts[i,axis,control]=len(valid)
        add=np.full((n,a.dim),np.nan)
        if len(raw):add[a.missing:]=raw
        h[cmd]=np.concatenate([h[cmd],add])[-m-2*(m//6):]
    return result,counts

def estimates(b):
    rep,rule=law(b)
    a=b.project(rep)
    raw,ncon=boundary(a,rule)
    pilot=np.concatenate([x for x,r in zip(a.x,a.run,strict=True) if r==1])
    mean=pilot.mean(0);sd=pilot.std(0)
    level=np.full((len(a.run),a.dim),np.nan)
    for r in [2,3]:
        ix,stats=models(a,{'base':rule},r)
        level[ix]=(mean-stats['base'][:,:,0])/sd
    if a.missing:pre=np.full((len(a.n),3,a.dim),np.nan)
    else:pre=np.arcsinh((b.early(rep)-mean)/sd)
    return raw,ncon,level,pre

def frames(base,b):
    raw,c,level,pre=estimates(b)
    s=paths(base,b,True) if b.dataset in ('Stieger','Wang') else None
    out=[]
    for i in np.flatnonzero(b.run>1):
        cmd=b.command[i];edge=b.actual[i]
        for j in range(b.dim):
            on=(cmd-1)//2==j
            group='1D' if b.dim==1 else ('requested' if on else 'orthogonal')
            y=(1 if edge%2 else -1) if edge>0 and (edge-1)//2==j else (np.nan if edge<0 else 0)
            first=early=np.nan
            if s is not None:
                v=np.diff(s[i][:26,j])/54.6
                if len(v):first=v[0]
                if np.isfinite(v).any():early=np.nanmean(v)
            out.append(dict(dataset=b.dataset,person=b.person,group=group,phase=b.run[i],axis=b.axis,cmd=cmd,
                     sources=c[i,j,0],held=c[i,j,1],Z=raw[i,j,0,0],edge_contrast=raw[i,j,0,1],
                     adjacent=raw[i,j,0,2],other=raw[i,j,1,0],step=first,early=early,signed=y,
                     mechanical=raw[i,j,0,3],level=level[i,j],B=pre[i,0,j],D=pre[i,2,j],
                     request=(1 if cmd%2 else -1) if on else np.nan))
    return out

def person(job):
    base,ds,p=job
    return pd.DataFrame([r for b in READERS[ds](base,p) for r in frames(base,b)])

def paired(a,key,terms):
    z=a[terms[0]]
    if len(terms)==2:z=z-a[terms[1]]
    y=a[key]
    ok=z.notna()&y.notna()
    s=(y[ok]*z[ok]).groupby(a.person[ok]).mean()
    if len(s)<2:return
    stats=describe(s)
    info=dict(events=int(ok.sum()),**stats)
    if key=='signed':
        valid=z.notna()
        lower=(z*y).fillna(-abs(z))[valid].groupby(a.person[valid]).mean()
        upper=(z*y).fillna(abs(z))[valid].groupby(a.person[valid]).mean()
        info.update(lower=lower.mean(),upper=upper.mean(),unknown=int(sum(valid&~ok)))
    return s,info

def summarize(t):
    scores=[];counts=[]
    for (ds,group),a in t.groupby(['dataset','group']):
        tag=dict(dataset=ds,group=group)
        counts.append(dict(**tag,events=len(a),eligible=a.Z.notna().sum(),both_cues=sum(a.sources==2),
                 inactive=a.other.notna().sum(),common=(a.Z.notna()&a.other.notna()).sum(),
                 people=a.loc[a.Z.notna(),'person'].nunique()))
        for key in ['step','early','signed','request','mechanical','level','B','D']:
            for terms in [('Z',),('edge_contrast',),('adjacent',),('other',),('Z','other')]:
                q=paired(a,key,terms)
                if q is None:continue
                s,info=q
                test=ds=='Stieger' and group in ['1D','orthogonal'] and key in ['step','signed'] and terms==('Z',)
                scores.append(dict(**tag,measure=key,contrast='-'.join(terms),primary=test,
                          exact=signflip(s) if ds=='Wang' else np.nan,**info))
    e=pd.DataFrame(scores)
    assert e.primary.sum()==4
    e.loc[e.primary,'holm']=holm(e.loc[e.primary,'p'])
    return dict(scores=e,coverage=pd.DataFrame(counts))

def run(base,dest,n):
    with ProcessPoolExecutor(max_workers=n) as pool:t=pd.concat(pool.map(person,jobs(base)),ignore_index=True)
    out=summarize(t)
    dest.mkdir(exist_ok=True,parents=True)
    for key,d in out.items():d.to_csv(dest/(key+'.csv'),index=False)
    print(out['coverage'].to_string(index=False))
    print(out['scores'].query("contrast=='Z'").pivot(index=['dataset','group'],columns='measure',values='estimate').round(5).to_string())
    print(out['scores'].query("primary or (measure=='signed' and contrast=='Z-other')")[['dataset','group','contrast','measure','n','estimate','lo','hi','positive','holm']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
