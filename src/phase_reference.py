"""S124. Schedule sensitivity of a one-bit or zero-bit state estimate."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from prompt_path_eval import cases,labels
from mature_reference import policy,maturity,model
from marginal_eval import first_units,bounds
from independent_reference import Independent
from marginal_reference import normalize
from contact_fast import batch,native
from stats_common import describe,holm

def alternative(x,axes,initial,route,L):
    d=len(route)
    selected=np.array(['HV'.index(c) for c in route])
    state=[Independent(L,initial[:d]) for _ in range(d)];output=[]
    for q,v in zip(x,axes,strict=True):
        m=np.stack([s.moments() for s in state])
        output.append(m[selected,np.arange(d)])
        state[v].consume(q)
    return normalize(np.array(output),initial[:d])

def policies(x,run,axes,initial,route,L):
    opts={}
    for key,r,m in [('L',run,'marginal'),('G',np.ones_like(run),'marginal'),('P',run,'pool')]:
        opts[key]=policy(x,r,axes,initial,route,L,m)
    opts['I']=alternative(x,axes,initial,route,L)
    np.testing.assert_array_equal(opts['L'][0][run==1],opts['G'][0][run==1])
    return opts

def evaluate(b):
    a=b.active
    opts=policies(a.x,a.run,(a.command-1)//2,b.initial,b.route,750)
    age=maturity(a.command,a.n,b.route,750)
    raw=np.concatenate(a.x);x=raw[np.r_[0,a.n.cumsum()[:-1]]]
    if b.dataset=='Stieger':ref=np.stack([p[0] for p in b.positions])
    else:ref=first_units(x,model(b))
    out=[]
    for key,(v,bad) in opts.items():
        f=first_units(x,v)
        if b.dataset=='Stieger':f=np.floor(f)
        loss=np.abs(f-ref)
        theta=np.repeat(v,a.n,axis=0)
        pred=batch((raw-theta[:,:,0])/theta[:,:,1],a.n,feedback=1.5)
        costs=bounds(pred,b.actual,a.command,a.n)
        for r in [1,2,3]:
            ix=a.run==r
            out.append(dict(**labels(b),method=key,run=r,events=ix.sum(),absolute=loss[ix].mean(1).sum(),
                bad=bad[ix].sum(),mature=age[ix].sum(),mature_abs=loss[ix][age[ix]].sum(),
                filling=(~age[ix]).sum(),filling_abs=loss[ix][~age[ix]].sum(),
                **{k:z[ix].sum() for k,z in costs.items()}))
    return out

def unit(job):return [v for b in cases(*job) for v in evaluate(b)]
def summarize(t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    keys=['dataset','axis','method','run'];fields=list(t.columns[t.columns.get_loc('events'):])
    grouped=t.groupby(keys)
    s=grouped[fields].sum()
    x=t.groupby(keys+['person'])[fields].sum()
    for k in fields:
        if k not in ['events','mature','filling']:
            den=k.split('_')[0] if k in ('mature_abs','filling_abs') else 'events'
            s['mean_'+k]=(x[k]/x[den].replace(0,np.nan)).groupby(level=keys).mean()
    s.to_csv(dest/'scores.csv')
    q=t[t.run>1].groupby(['dataset','person','method'])[fields].sum()
    u=(q.absolute/q.events).unstack()
    print(u.groupby('dataset').mean().round(5))
    rows=[]
    for ds,v in u.groupby('dataset'):
        for k in ('L','I','P'):
            rows.append(dict(dataset=ds,control=k,primary=ds!='Kim_practice' and k!='P',
                      **describe(v[k]-v['G'])))
    effects=pd.DataFrame(rows)
    use=effects.primary;assert use.sum()==6
    effects.loc[use,'holm']=holm(effects.loc[use,'p'])
    effects.loc[use,'holm_sign']=holm(effects.loc[use,'sign_p'])
    effects.to_csv(dest/'primary.csv',index=False)
    print(effects[['dataset','control','estimate','lo','hi','positive','n','holm','holm_sign']].round(6).to_string(index=False))
    main=t[t.run>1].groupby(['dataset','axis','person','method'])[fields].sum()
    late=(main.absolute/main.events).unstack().groupby(['dataset','axis']).mean()
    late.to_csv(dest/'late.csv')
    print(late.round(5).to_string())
def run(base,stg,fer,tmp,dest,workers):
    native()
    j=[(base,stg,fer,ds,p) for ds,n in [('Stieger',62),('Forenzo',25),('Kim',37)] for p in range(1,n+1)]
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([z for part in pool.map(unit,j) for z in part])
    assert len(t)==4343*3*4
    tmp.mkdir(exist_ok=True,parents=True);t.to_csv(tmp/'phase_costs.csv.gz',index=False)
    summarize(t,dest)
if __name__=='__main__':run(*map(Path,sys.argv[1:6]),int(sys.argv[6]))
