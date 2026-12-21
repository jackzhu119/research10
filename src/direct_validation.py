"""S119. Original double-precision validation and comparison to the reduced data."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys,argparse
import numpy as np
import pandas as pd
from direct_blocks import stieger
from first_update import Program
from first_update_eval import evaluate,summarize
from iid_history import count
from precision_stieger import pos,integer
from permutation_clock import native
from cursor import render,binding
from path_decode import bank
from clock_code import infer
from contact_fast import batch
from public_files import ROOT

def modes(a,route):
    ix,slot,support,pred,_,models,index=bank(a,('carry',route,750))
    choice,_,_,_,cert=infer(pred[:,:,1],a.n[ix],support)
    tags={'carry':np.zeros(len(ix),int),'prefix':choice[:-1],'full':np.full(len(ix),choice[-1])}
    selected={}
    for key,c in tags.items():
        take=np.zeros(len(a.n),int)
        take[ix]=index[np.arange(len(c)),c]
        selected[key]=take
    return models,selected

def affine(models,take):
    t=np.arange(len(take))
    mu=np.stack([b.mu for b in models])[take,t]
    sd=np.stack([b.sd for b in models])[take,t]
    assert np.isfinite(sd).all() and np.all(sd>0)
    return mu,sd

def eval_stream(a,route,actual,position):
    models,selected=modes(a,route)
    raw=np.concatenate(a.x)
    obs=np.concatenate(position)
    first=np.r_[0,a.n.cumsum()[:-1]]
    assert len(first)==len(a.n) and obs.shape==raw.shape
    cached={}
    for label,take in selected.items():
        key=take.tobytes()
        if key not in cached:
            mu,sd=affine(models,take)
            z=(raw-np.repeat(mu,a.n,axis=0))/np.repeat(sd,a.n,axis=0)
            pred=batch(z,a.n,feedback=1.5,cap=a.cap)
            screen=pos(raw[first],mu,sd)
            view=np.column_stack([render(54.6*d,a.n)[1] for d in z.T])
            hit=(pred[:,0]==actual)&(pred[:,1]==a.n)
            same=(np.abs(screen-obs[first])<=1.e-6)
            cached[key]=pred,view,hit,same,screen
        pred,view,hit,same,screen=cached[key]
        yield label,dict(pred=pred,view=view,hit=hit,same=same,screen=screen),obs,first

def score_pair(b,old,sample):
    a=b.active;tags=dict(sample=sample,axis=b.axis)
    if old is not None:
        for field in ('n','command','run'):np.testing.assert_array_equal(getattr(a,field),getattr(old,field))
        controls={label:r for label,r,_,_ in eval_stream(old,b.route,b.actual,b.positions)}
    for label,r,obs,first in eval_stream(a,b.route,b.actual,b.positions):
        for g in range(1,4):
            order=np.arange(len(a.n))
            focal=(order>=a.dim*2+1)&(order<a.dim*2+9)
            for part,mask in ([('focal',focal),('other',~focal)] if g==1 else [('other',True)]):
                j=(a.run==g)&mask
                m=np.repeat(j,a.n)
                view=r['view'];pred=r['pred']
                valid=integer(obs[first])&j[:,None]
                shown=np.isfinite(obs)&m[:,None]
                match=(abs(view-obs)<=1.e-6)
                out=dict(**tags,mode=label,run=g,window=part,events=j.sum(),
                    coordinates=int(j.sum())*a.dim,integer=valid.sum(),fractional=(~integer(obs[first])&j[:,None]).sum(),
                    first_exact=(r['same']&valid).sum(),joint=r['hit'][j].sum(),
                    wrong_tick=(pred[j,1]!=a.n[j]).sum(),wrong_code=(pred[j,0]!=b.actual[j]).sum(),
                    censored=(pred[j,1]<0).sum(),opportunities=int(a.n[j].sum())*a.dim,
                    measured=shown.sum(),display_exact=(match&shown).sum(),
                    missing_both=(~np.isfinite(view)&~np.isfinite(obs)&m[:,None]).sum())
                if old is not None:
                    s=controls[label]
                    out.update(old_joint=s['hit'][j].sum(),joint_gain=(~s['hit']&r['hit']&j).sum(),
                      joint_loss=(s['hit']&~r['hit']&j).sum(),old_first=(s['same']&valid).sum(),
                      first_gain=(~s['same']&r['same']&valid).sum(),first_loss=(s['same']&~r['same']&valid).sum(),
                      old_display=((abs(s['view']-obs)<=1.e-6)&shown).sum())
                yield out

def unit(job):
    cache,p,base,correction=job
    selection=pd.read_csv(ROOT/'results/S118/sample.csv').set_index(['person','visit'])['sample']
    reference={}
    if base is not None:
        from repr_blocks import stieger as compact
        from memory_boundary import law
        for b in compact(base,p,correction):
            r,_=law(b);reference[b.visit,b.axis,b.group]=b.project(r)
    results=[];movement=[];timing=[];oracle=[]
    for b in stieger(cache,p):
        a=b.active
        old=reference[b.visit,b.axis,b.group] if base is not None else None
        results.extend(score_pair(b,old,selection.get((p,b.visit),'remaining')))
        tag=dict(person=p,dataset='Stieger',axis=b.axis,kind='cold')
        pos=np.array([x[0] for x in b.positions])
        u,v=evaluate(tag,Program(a.dim,750,54.6),{()},a.x,a.command,pos)
        movement.extend(u);oracle.append(v)
        timing.extend(count(b.first()))
    return results,movement,oracle,timing

def run(cache,dest,workers,base=None,correction=None):
    native();binding()
    from contact_fast import native as contact_native
    contact_native()
    with ProcessPoolExecutor(workers) as pool:
        out=list(pool.map(unit,[(cache,p,base,correction) for p in range(1,63)]))
    v,t,d,q=[pd.DataFrame([value for rows in table for value in rows]) for table in zip(*out,strict=True)]
    assert len(t)==598*6*2 and len(q)==598*6*3
    dest.mkdir(exist_ok=True,parents=True)
    result=v.groupby(['sample','axis','mode','run','window']).sum(numeric_only=True)
    result.to_csv(dest/'precision.csv')
    print(v.groupby('mode').sum(numeric_only=True).drop(columns='run').to_string())
    print(v.query("mode=='prefix' & window!='focal'").groupby('sample').sum(numeric_only=True).drop(columns='run').to_string())
    for _,r in v.groupby('mode'):
        assert r.events.sum()==269099
    assert ((v.integer+v.fractional)==v.coordinates).all()
    if base is not None:
        assert (v.joint-v.old_joint==v.joint_gain-v.joint_loss).all()
        assert (v.first_exact-v.old_first==v.first_gain-v.first_loss).all()
        assert v.query("run==1 & mode=='carry' & window=='focal'").eval('integer-old_first').sum()==37
    s116=dest/'movement';s116.mkdir(exist_ok=True)
    summarize(t,d,s116)
    fields=['events','correct','axis_hit','mass','supported','singleton','singleton_hit']
    keys=['axis','lag'];u=q.groupby(keys+['person'])[fields].sum()
    w=q.groupby(keys)[fields].sum()
    for k in fields[1:]:w['macro_'+k]=(100*u[k]/u.events).groupby(level=keys).mean()
    w.to_csv(dest/'timing.csv')
    print(w[['events','macro_correct','macro_axis_hit','macro_supported','singleton','singleton_hit']].round(4).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--workers',default=1,type=int)
    parser.add_argument('--reference',type=Path,nargs=2,help='Optionally compare against S72 features and S96 overlay')
    a=parser.parse_args()
    run(a.cache,a.dest,a.workers,*(a.reference or []))
