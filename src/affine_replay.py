"""S62. Prefix-only state estimation, followed by matched tail and terminal checks."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from movement_blocks import blocks
from controller import Replay
from continuous_clock import mapping,signflip
from unsigned_affine import signed,magnitude
from terminal_order import choices
from stats_common import describe,holm

def trials(base,ds,p):
    rows=[];waves=[];motion=[]
    for b in blocks(base,ds,[p]):
        past=Replay(2)
        for i in range(len(b.n)):
            cmd=int(b.command[i]);n=int(b.n[i])
            x=b.steps[i].astype(float)@mapping().T
            path=b.points[i]
            if b.run[i]==3:
                valid_length=n>8
                eligible=valid_length and np.isfinite(path[3:9]).all()
                rows.append(dict(dataset=ds,person=p,visit=b.visit,block=b.block,slot=i,n=n,cmd=cmd,edge=int(b.actual[i]),
                                 eligible=eligible,short=not valid_length,missing=valid_length and not eligible))
                if eligible:
                    ref=past.references()['P' if ds=='Wang' else 'H']
                    sd=np.sqrt(ref[1]-ref[0]**2)
                    waves.append(np.stack([x[:5].sum(0),x.sum(0),ref[0],sd,x[5:-1].sum(0),
                                           path[-1]-path[8],*x[:5]]))
                    motion.append(np.diff(path[3:9],axis=0))
            if len(x):past.observe(cmd,x)
    d=pd.DataFrame(rows)
    return d,np.stack(waves),np.stack(motion)

def fit(x,v):
    return {'Unordered':magnitude(x,np.sort(abs(v),axis=2)),
            'NamedUnsigned':magnitude(x,abs(v),False),
            'Signed':signed(x,v),
            'Reversed':magnitude(x,abs(v[:,::-1]))}

def replay(d,a,v,extra=None):
    n=d.n.to_numpy()
    sx,total,mu,sd,tail,change=a[:,:6].transpose(1,0,2)
    x=a[:,6:]
    assert np.all(n>8) and np.isfinite(x).all() and np.isfinite(v).all()
    assert np.allclose(sx,x.sum(1))
    model=fit(x,v)
    if extra is not None:model.update(extra)
    first=model['Unordered']
    model.update(History=(1/sd,-mu/sd,np.full(len(n),np.nan)),
                 Prefix=(np.zeros_like(first[0]),first[0]*sx/5+first[1],first[2]))
    results=[];row=np.arange(len(d));edge=d.edge.to_numpy();cmd=d.cmd.to_numpy()
    for name,(g,b,cost) in model.items():
        end=total*g+(n-3)[:,None]*b
        out=choices(end)
        yhat=tail*g+(n-9)[:,None]*b
        good=(n>=10)&np.isfinite(change).all(1)
        denom=np.linalg.norm(change,axis=1)*np.linalg.norm(yhat,axis=1)
        cosine=np.divide((change*yhat).sum(1),denom,out=np.zeros(len(n)),where=denom>0)
        cosine[~good]=np.nan
        z=d.copy()
        z['method']=name
        z['correct']=np.where(edge>0,100*out[row,np.maximum(edge-1,0)],np.nan)
        z['goal']=100*out[row,cmd-1]
        z['cosine']=cosine
        z['rmse']=np.sqrt(cost/10)
        z['degenerate']=(g==0).any(1)
        z['tie']=(out>0).sum(1)>1
        z['gain_x']=g[:,0];z['gain_y']=g[:,1]
        results.append(z)
    return pd.concat(results,ignore_index=True)

def participant(job):
    d,x,v=trials(*job)
    s=d[d.eligible].reset_index(drop=True)
    return d,replay(s,x,v)

def aggregate(d,t):
    counts=[];support=[];scores=[];tests=[];bounds=[]
    for ds,g in d.groupby('dataset'):
        events=g.edge!=0
        avail=g.eligible&(g.edge>0)
        counts.append(dict(dataset=ds,people=g.person.nunique(),trials=len(g),reached=events.sum(),
            unknown=(g.edge<0).sum(),short=g.short.sum(),missing=g.missing.sum(),
            known_valid=avail.sum(),lost_reached=(events&~avail).sum(),mistakes=sum(avail&(g.edge!=g.cmd))))
        z=t[t.dataset==ds]
        miss=(z.edge>0)&(z.edge!=z.cmd)
        known=z.edge>0
        env=g.assign(valid=avail,reached=events).groupby('person')[['reached','valid']].sum()
        for m,s in z.groupby('method'):
            support.append(dict(dataset=ds,method=m,cases=len(s),zero_gain=sum(s.degenerate),tied=sum(s.tie),
                           rmse_median=s.rmse.median() if s.rmse.notna().any() else None,gain_x_median=s.gain_x.median(),
                           gain_y_median=s.gain_y.median(),tail_coverage=s.cosine.notna().sum()))
            low=s.groupby('person').correct.sum()/env.reached
            high=low+100*(1-env.valid/env.reached)
            bounds.append(dict(dataset=ds,method=m,lo=low.mean(),hi=high.mean()))
        for key,field,mask in [('reached','correct',known),('misses','correct',miss),('goal_miss','goal',miss),
                               ('goal','goal',z.cmd>0),('tail','cosine',z.cosine.notna())]:
            a=z[mask].groupby(['person','method'])[field].mean().unstack()
            assert np.isfinite(a).all().all()
            for name,val in a.items():
                scores.append(dict(dataset=ds,metric=key,method=name,people=len(a),mean=val.mean(),
                      median=val.median(),sd=val.std(),minimum=val.min(),maximum=val.max()))
                if name=='Unordered':continue
                primary=ds=='Wang' and key=='reached' and name in ['History','Reversed','Prefix']
                diff=a.Unordered-val
                tests.append(dict(dataset=ds,metric=key,method='Unordered',base=name,primary=primary,
                       exact=signflip(diff) if ds=='Wang' else np.nan,**describe(diff)))
    e=pd.DataFrame(tests)
    assert e.primary.sum()==3
    e.loc[e.primary,'holm_exact']=holm(e.loc[e.primary,'exact'])
    return dict(coverage=pd.DataFrame(counts),fits=pd.DataFrame(support),scores=pd.DataFrame(scores),
                effects=e,bounds=pd.DataFrame(bounds))

def run(base,dest,workers):
    dest.mkdir(exist_ok=True,parents=True)
    inputs=[(base,ds,p) for ds,n in [('Stieger',62),('Wang',8)] for p in range(1,n+1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(participant,inputs))
    d,t=(pd.concat(a,ignore_index=True) for a in zip(*rows))
    out=aggregate(d,t)
    for name,df in out.items():df.to_csv(dest/(name+'.csv'),index=False)
    print(out['coverage'].to_string(index=False))
    print(out['scores'].pivot(index=['dataset','metric'],columns='method',values='mean').round(4).to_string())
    f=out['effects']
    print(f[f.primary][['base','estimate','lo','hi','positive','holm_exact']].round(5).to_string(index=False))
    print(out['bounds'].round(4).to_string(index=False))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
