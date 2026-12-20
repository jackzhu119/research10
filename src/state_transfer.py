"""Separate zero shift and relative gain, then move the calibration into the past."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from movement_blocks import blocks
from controller import Replay
from continuous_clock import mapping,signflip
from unsigned_affine import magnitude
from terminal_order import choices
from stats_common import describe,holm

def stream(b):
    past=Replay(2)
    rows=[];data=[];motion=[]
    for i in range(len(b.n)):
        x=b.steps[i].astype(float)@mapping().T
        cmd=int(b.command[i]);n=int(b.n[i])
        if b.run[i]==3:
            path=b.points[i]
            eligible=n>8 and np.isfinite(path[3:9]).all()
            mu,m2=past.references()['P' if b.dataset=='Wang' else 'H']
            sd=np.sqrt(m2-mu**2)
            rows.append(dict(dataset=b.dataset,person=b.person,visit=b.visit,block=b.block,slot=i,n=n,cmd=cmd,
                             edge=b.actual[i],eligible=eligible))
            data.append(np.stack([x.sum(0),mu,sd]))
            if eligible:motion.append((x[:5],np.diff(path[3:9],axis=0)))
        if len(x):past.observe(cmd,x)
    d=pd.DataFrame(rows)
    fits=np.full((len(d),2,2),np.nan)
    if motion:
        xf,v=(np.stack(z) for z in zip(*motion,strict=True))
        g,a,_=magnitude(xf,np.sort(abs(v),axis=-1))
        fits[d.eligible]=np.stack([g,a],axis=1)
    return d,np.stack(data),fits

def substitute(total,count,mu,sd,g,a):
    """Return two hybrid endpoints and an eligibility mask. A single zero gain makes its zero unknown."""
    positive=(g>0).all(axis=1)
    zero=-np.divide(a,g,out=np.zeros_like(g),where=g>0)
    return (total-count*mu)*g,(total-count*zero)/sd,positive

def evaluate(d,x,fits):
    assert d[['dataset','person','visit','block']].drop_duplicates().shape[0]==1
    assert (np.diff(d.slot)==1).all()
    total,mu,sd=x.transpose(1,0,2)
    n=np.maximum(d.n.to_numpy()-3,0)[:,None]
    g,b=fits.transpose(1,0,2)
    edge=d.edge.to_numpy()
    known=(edge>0)&(n[:,0]>0)
    now=d.eligible.to_numpy()
    assert np.array_equal(np.all(np.isfinite(fits),axis=(1,2)),now)
    def score(vel,mask):
        assert np.isfinite(vel[mask]).all()
        out=np.full(len(d),np.nan)
        out[mask]=100*choices(vel[mask])[np.arange(mask.sum()),edge[mask]-1]
        return out
    def shift(z,k):
        out=np.roll(z,k,axis=0)
        out[0 if k>0 else -1]=False if z.dtype==bool else np.nan
        return out
    z=d.copy()
    prev=shift(now,1);fut=shift(now,-1)
    z['history']=score((total-n*mu)/sd,known)
    z['current']=score(total*g+n*b,known&now)
    z['previous']=score(total*shift(g,1)+n*shift(b,1),known&prev)
    z['following']=score(total*shift(g,-1)+n*shift(b,-1),known&fut)
    z['priorH']=shift(d.cmd.to_numpy()<=2,1)
    gain,zero,ok=substitute(total,n,mu,sd,g,b)
    z['gain']=score(gain,known&now&ok)
    z['zero']=score(zero,known&now&ok)
    z['zero_part']=.5*(z.zero-z.history+z.current-z.gain)
    z['gain_part']=.5*(z.gain-z.history+z.current-z.zero)
    cond=known&now&ok
    np.testing.assert_allclose((z.zero_part+z.gain_part)[cond],(z.current-z.history)[cond])
    return z

def participant(job):
    base,ds,p=job
    return pd.concat([evaluate(*stream(b)) for b in blocks(base,ds,[p])],ignore_index=True)

def aggregate(t):
    scores=[];tests=[];counts=[]
    for ds,d in t.groupby('dataset'):
        ok=d.zero.notna();lag=d.previous.notna()
        triple=lag&d.current.notna()&d.following.notna()
        counts.append(dict(dataset=ds,people=d.person.nunique(),reached=sum(d.edge>0),eligible_reached=d.current.notna().sum(),
            zero_undefined=sum(d.current.notna()&~ok),decomposition=ok.sum(),previous=lag.sum(),
            previous_without_current=sum(lag&~d.eligible),triples=triple.sum()))
        def summarize(group,k,methods,pairs):
            s=d.loc[k]
            vals=s.groupby('person')[methods].mean()
            assert np.isfinite(vals).all().all()
            for m,x in vals.items():
                scores.append(dict(dataset=ds,group=group,people=len(x),trials=len(s),method=m,mean=x.mean(),
                            minimum=x.min(),maximum=x.max(),median=x.median()))
            for m1,m2 in pairs:
                x=vals[m1]-vals[m2]
                primary=ds=='Wang' and (group,m1,m2) in [('decomposition','zero_part','gain_part'),('lag','previous','history')]
                tests.append(dict(dataset=ds,group=group,method=m1,base=m2,primary=primary,
                             exact=signflip(x) if ds=='Wang' else np.nan,**describe(x)))
        summarize('decomposition',ok,['history','current','zero','gain','zero_part','gain_part'],
                  [('zero_part','gain_part'),('current','history'),('current','zero'),('current','gain')])
        summarize('lag',lag,['history','previous'],[('previous','history')])
        for name,mask in [('triple',triple),('pastH',triple&d.priorH),('pastV',triple&~d.priorH)]:
            summarize(name,mask,['history','previous','current','following'],
                [('current','previous'),('previous','following'),('previous','history')])
    tests=pd.DataFrame(tests)
    assert tests.primary.sum()==2
    tests.loc[tests.primary,'holm_exact']=holm(tests.loc[tests.primary,'exact'])
    return {'support':pd.DataFrame(counts),'scores':pd.DataFrame(scores),'tests':tests}

def run(base,dest,workers):
    inputs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:t=pd.concat(pool.map(participant,inputs),ignore_index=True)
    out=aggregate(t)
    dest.mkdir(exist_ok=True,parents=True)
    for name,z in out.items():z.to_csv(dest/(name+'.csv'),index=False)
    print(out['support'].to_string(index=False))
    print(out['scores'].pivot(index=['dataset','group'],columns='method',values='mean').round(4).to_string())
    print(out['tests'].query("primary or group=='lag'")[['dataset','group','method','base','estimate','lo','hi','positive','holm_exact']].round(5).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
