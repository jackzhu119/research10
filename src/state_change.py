"""Recover changes of the affine controller from completed signed trajectories."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from movement_blocks import blocks
from controller import Replay
from continuous_clock import mapping,signflip
from stats_common import describe,holm
REFS=['H','V','own','F','P']
KEY=['dataset','person','visit','block','axis']
def affine(x,v):
    if len(x)<2 or not (np.isfinite(x).all() and np.isfinite(v).all()):
        return np.full((3,2),np.nan)
    dx=x-x.mean(0)
    den=(dx*dx).sum(0)
    g=np.divide((dx*(v-v.mean(0))).sum(0),den,out=np.full(2,np.nan),where=den>0)
    zero=x.mean(0)-np.divide(v.mean(0),g,out=np.full(2,np.nan),where=g>0)
    e=v-v.mean(0)-g*dx
    return np.stack([g,zero,np.sqrt((e**2).mean(0))])

def measure(x,path):
    assert len(path)-3==len(x) or len(path)<4 and not len(x)
    v=np.diff(path[3:],axis=0)
    a=x[:-1]
    good=np.isfinite(v).all(1)
    a=a[good];v=v[good]
    if len(a)<5:return len(a),np.full((3,2),np.nan),np.full((2,2),np.nan)
    fitted=affine(a,v)
    g,z,r=affine(a[::2],v[::2])
    h,y,s=affine(a[1::2],v[1::2])
    both=(g>0)&(h>0)
    return len(a),fitted,np.stack([abs(z-y),abs(np.log(np.divide(g,h,out=np.full(2,np.nan),where=both)))])

def state(b):
    x=[w.astype(float)@mapping().T for w in b.steps]
    pilot=np.concatenate([z for z,r in zip(x,b.run,strict=True) if r==1])
    mu=pilot.mean(0);sd=pilot.std(0)
    assert (sd>0).all()
    past=Replay(2)
    trial=[]
    for i,(z,path,r,cmd) in enumerate(zip(x,b.points,b.run,b.command,strict=True)):
        ref=past.references()
        n,(g,zero,error),(ze,ge)=measure(z,path)
        exp=(z.sum(0)-len(z)*zero)/sd
        if r>=2:assert ref
        for j,axis in enumerate('XY'):
            trial.append(dict(dataset=b.dataset,person=b.person,visit=b.visit,block=b.block,slot=i,
                run=r,axis=axis,cmd=cmd,n=b.n[i],observed=n,gain=g[j],zero=(zero[j]-mu[j])/sd[j],
                rms=error[j],split=ze[j]/sd[j],gain_split=ge[j],exposure=exp[j],scale=sd[j],
                **{key:(ref[key][0,j]-mu[j])/sd[j] if ref else np.nan for key in REFS}))
        if len(z):past.observe(cmd,z)
    return pd.DataFrame(trial)

def transitions(t):
    t=t.sort_values(KEY+['slot']).copy().reset_index(drop=True)
    groups=t.groupby(KEY)
    t['ordinal']=groups.slot.cumcount()
    t['order']=t.groupby(KEY+['run']).slot.cumcount()
    t['half']=np.where(t.order*2<t.groupby(KEY+['run']).slot.transform('size'),'first','last')
    t['lg']=np.log(t.gain.where(t.gain>0))
    future=groups[['slot','run','zero','lg','exposure']+REFS].shift(-1)
    assert ((future.slot==t.slot+1)|future.slot.isna()).all()
    for key in ['zero','lg']+REFS:t['d_'+key]=future[key]-t[key]
    t['incoming']=future.exposure
    t['cross']=future.run.ne(t.run)&future.run.notna()
    return t

def distance(z,h):
    # P(H > V) with half-credit for ties. All comparisons within an observed run.
    mask=np.isfinite(z);z=z[mask];h=h[mask]
    x=z[h];y=z[~h]
    return ((x[:,None]>y).sum()+.5*(x[:,None]==y).sum(),len(x)*len(y))

def rankcor(x,y):
    a,b=np.asarray(x),np.asarray(y)
    valid=np.isfinite(a)&np.isfinite(b);a=a[valid];b=b[valid]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return np.nan
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]

def participant(job):
    base,ds,p=job
    return pd.concat([state(b) for b in blocks(base,ds,[p])],ignore_index=True)

def aggregate(t):
    u=t[t.run>=2]
    counts=[];shift=[];changes=[];refs=[];diagnostics=[]
    key=['dataset','run','axis']
    for group,s in u.groupby(key):
        tag=dict(zip(key,group,strict=True))
        within=s[~s.cross&s.d_zero.notna()]
        counts.append(dict(**tag,trials=len(s),too_short=sum(s.observed<5),nonpositive=sum(s.gain<=0),
                      paired_levels=sum(s.zero.notna()),valid_splits=sum(s.split.notna()),within=len(within),
                      after_H=sum(within.cmd<=2),after_V=sum(within.cmd>2)))
    for (ds,p,r,ax),s in u.groupby(['dataset','person','run','axis']):
        tag=dict(dataset=ds,person=p,run=r,axis=ax)
        z=s[~s.cross&s.d_zero.notna()]
        for v in ['zero','lg']:
            a,b=np.array([distance(abs(q['d_'+v].to_numpy()),q.cmd.to_numpy()<=2) for _,q in z.groupby(['visit','block'])]).sum(0)
            shift.append(dict(**tag,variable=v,U=a/b,comparisons=b))
        for name,k in [('all',z),('H',z[z.cmd<=2]),('V',z[z.cmd>2])]:
            changes.append(dict(**tag,prompt=name,absolute=k.d_zero.abs().median(),gain_change=k.d_lg.abs().median(),
                   exposure=rankcor(k.d_zero,k.exposure),future=rankcor(k.d_zero,k.incoming),
                   split=k.split.median(),gain_split=k.gain_split.median(),rms=k.rms.median()))
        before=t[(t.dataset==ds)&(t.person==p)&(t.run==r-1)&(t.axis==ax)&t.cross]
        diagnostics.append(dict(**tag,entry=before.d_zero.abs().median(),entry_gain=before.d_lg.abs().median(),
                             within=z.d_zero.abs().median(),gain=s.gain.median(),rms=s.rms.median(),gain_sd=(s.gain*s.scale).median()))
        for half,k in [('all',s),('first',s[s.half=='first']),('last',s[s.half=='last'])]:
            pair=k[k.d_zero.notna()&~k.cross]
            data=k[k.zero.notna()]
            for m in REFS:
                refs.append(dict(**tag,period=half,history=m,level=(data.zero-data[m]).abs().median(),
                          change=(pair.d_zero-pair['d_'+m]).abs().median(),rho=rankcor(pair.d_zero,pair['d_'+m]),
                          avg_change=(pair.d_zero-pair['d_'+m]).abs().mean()))
    tests=[]
    for (ds,r,ax,v),g in pd.DataFrame(shift).groupby(key+['variable']):
        u=g.U.to_numpy()
        stats=describe(u,null=.5)
        tests.append(dict(dataset=ds,run=r,axis=ax,variable=v,primary=r==3 and v=='zero',comparisons=int(g.comparisons.sum()),
                          test_p=signflip(u-.5) if ds=='Wang' else stats['p'],**stats))
    e=pd.DataFrame(tests)
    for ds in e.dataset.unique():
        k=e.primary&e.dataset.eq(ds);assert k.sum()==2
        e.loc[k,'holm']=holm(e.loc[k,'test_p'])
    def summarize(rows,cols):return pd.DataFrame(rows).drop(columns='person').groupby(key+cols).mean().reset_index()
    return dict(support=pd.DataFrame(counts),tests=e,changes=summarize(changes,['prompt']),
                references=summarize(refs,['period','history']),diagnostics=summarize(diagnostics,[]))

def all_data(base,workers):
    jobs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:t=pd.concat(pool.map(participant,jobs),ignore_index=True)
    return transitions(t)

def run(base,dest,workers):
    out=aggregate(all_data(base,workers))
    dest.mkdir(exist_ok=True,parents=True)
    for name,z in out.items():z.to_csv(dest/(name+'.csv'),index=False)
    print(out['support'].to_string(index=False))
    print(out['tests'].query("run==3")[['dataset','axis','variable','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
    print(out['diagnostics'].round(5).to_string(index=False))
    print(out['changes'].query("run==3").round(5).to_string(index=False))
    print(out['references'].query("run==3 and period=='all'").round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
