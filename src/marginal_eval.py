"""S120. Real fixed-input comparisons for command-independent references.
No extrapolation after the end of the observed packet.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from marginal_reference import Marginal,Pool,prior_states
from direct_blocks import stieger,forenzo
from contact_fast import batch,native
from native_signal import Axes
from stats_common import describe,holm

def reference(z):
    h=Axes(z.initial,z.route)
    v=[]
    for k,a in zip(z.prompt,z.packets,strict=True):
        v.append(h.affine())
        h.consume(k,a)
    return np.stack(v)

def bounds(predicted,observed,prompt,n):
    reached,tick=predicted.T
    unknown=reached<0;known=~unknown
    if (unknown&(n==151)).any():raise ValueError('Unresolved expression at cap')
    assert (tick<=n).all() and (tick[known]>0).all() and np.isin(observed,[0,1,2,3,4]).all()
    same=known&(reached==observed)
    success=known&(reached==prompt)
    return dict(joint=same&(tick==n),unknown=unknown,edge_lower=same,edge_upper=same|unknown,
        hit_lower=success,hit_upper=success|unknown,factual_hit=observed==prompt,
        early=known&(tick<n),candidate_timeout=reached==0)

def first_units(x,parameters):
    v=54.6*(x-parameters[:,:,0])/parameters[:,:,1]
    return np.clip(2047.5+v,204.75,3890.25)

def assess(z):
    n=np.array(list(map(len,z.packets)));a=np.arange(len(n))
    width=2*len(z.route)
    ref=reference(z);init=z.initial[:width//2]
    assert np.isfinite(ref).all() and (ref[:,:,1]>0).all()
    opts={'actual':(ref,np.zeros((len(n),width//2),bool))}
    for key,engine in [('horizon',Pool(width*750,init)),('two',Pool(1500,init)),('marginal',Marginal(width,750,init))]:
        if key=='two' and width==2:opts[key]=opts['horizon'];continue
        opts[key]=prior_states(engine,z.packets)
    raw=np.concatenate(z.packets);first=raw[np.r_[0,n.cumsum()[:-1]]]
    cursor=first_units(first,ref);out=[]
    for key,(theta,fallback) in opts.items():
        p=np.repeat(theta,n,axis=0)
        prediction=batch((raw-p[:,:,0])/p[:,:,1],n,feedback=1.5)
        coord=first_units(first,theta)
        val=bounds(prediction,z.edge,z.prompt,n)
        val.update(events=np.ones(len(n),int),fallback=fallback.sum(1),
           first_mae=abs(cursor-coord).mean(1),
           integer_match=(np.floor(cursor)==np.floor(coord)).all(1),
           center_units=(abs(theta[:,:,0]-ref[:,:,0])/ref[:,:,1]).mean(1),
           log_scale=abs(np.log(theta[:,:,1]/ref[:,:,1])).mean(1))
        for span,mask in [('start',a<width),('main',a>=width)]:
            out.append(dict(**z.fields(),model=key,span=span,**{k:x[mask].sum() for k,x in val.items()}))
    return out

def blocks(stg,fer,dataset,p):
    return stieger(stg,p) if dataset=='Stieger' else forenzo(fer,p,True)

def unit(job):
    return [row for b in blocks(*job) for row in assess(b.first())]

def summarize(t,dest):
    keys=['dataset','axis','span','model'];fields=list(t.columns[t.columns.get_loc('span')+1:])
    groups=t.groupby(keys)
    s=groups[fields].sum().join(groups.person.nunique().rename('people')).join(groups.size().rename('runs'))
    x=t.groupby(keys+['person'])[fields].sum()
    for k in fields:
        if k!='events':s['mean_'+k]=(x[k]/x.events).groupby(level=keys).mean()
    dest.mkdir(exist_ok=True,parents=True)
    s.to_csv(dest/'estimates.csv')
    print(s.reset_index().query("span=='main' & model!='two'")[['dataset','axis','model','events','fallback','mean_first_mae','mean_integer_match',
         'mean_joint','mean_hit_lower','mean_hit_upper','mean_factual_hit','mean_unknown']].round(4).to_string(index=False))
    out=[]
    for (ds,ax),a in t.query("span=='main'").groupby(['dataset','axis']):
        p=a.groupby(['person','model'])[['first_mae','events']].sum()
        q=(p.first_mae/p.events).unstack()
        out.append(dict(dataset=ds,axis=ax,**describe(q.horizon-q.marginal)))
    e=pd.DataFrame(out)
    e['holm']=holm(e.p);e['holm_sign']=holm(e.sign_p)
    e.to_csv(dest/'primary.csv',index=False)
    print(e[['dataset','axis','n','estimate','lo','hi','positive','holm','holm_sign']].round(6).to_string(index=False))

def run(stg,fer,tmp,dest,workers):
    native()
    j=[(stg,fer,ds,p) for ds,n in [('Stieger',62),('Forenzo',25)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([z for part in pool.map(unit,j) for z in part])
    assert len(t)==(3588+475)*8
    tmp.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'marginal.csv.gz',index=False)
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
