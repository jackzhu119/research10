"""S112. Axis versus sign of retrospective order predictions."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from native_signal import project
from packet_source import jobs,examples,ROOT
from repr_blocks import stieger,kim,data
from memory_boundary import law
from permutation_clock import native
from stats_common import describe,holm
from orient import infer

def evidence(job):
    base,correction,ds,p=job
    if ds=='Simulated':
        for seed in range(p,p+16):
            for i,route in enumerate(['H','HH','HV']):
                yield np.random.default_rng([7134021,seed,i]).normal(size=(2,24,len(route)))
        return
    if ds=='Forenzo':
        t=pd.read_csv(ROOT/'results/S27/source.csv')
        t=t[(t.person==p)&(t.slack==4000)]
        for (person,v,axis,task),g in t.groupby(['person','session','axis','native_task']):
            a=g.sort_values('native_run')
            for i in range(0,len(a),3):
                name=a.iloc[i].source
                _,_,pre=data(base,'Forenzo',name)
                q=pre[:24,:,0,2 if axis=='LR' else 1].astype(float)
                columns=[0,1] if axis=='2D' else ([0] if axis=='LR' else [1])
                yield np.stack([project(q[:,j],task)[:,columns] for j in [0,2]])
        return
    source=stieger(base,p,correction) if ds=='Stieger' else kim(base,p)
    for b in source:
        rep,_=law(b)
        assert (b.run==1).sum()>=24
        pred=b.early(rep)[:24]
        yield np.stack([pred[:,0],pred[:,2]])

def unit(job):
    out=[]
    _,_,ds,p=job
    rng=np.random.default_rng([20261221,p,['Simulated','Kim','Forenzo','Stieger'].index(ds)])
    for z,(before,late) in zip(examples(job),evidence(job),strict=True):
        estimates,supported,count=infer(before,late,z.engine(),rng)
        true=z.prompt[:24]-1
        w=z.engine().dim*2
        regular=bool(np.all(np.sort(true.reshape(-1,w))==np.arange(w)))
        for name,a in estimates.items():
            assert a.shape==(24,w)
            hits=a[np.arange(24),true]
            axis=hits+a[np.arange(24),true^1]
            if name=='no_scores':np.testing.assert_allclose(hits,axis/2,atol=0,rtol=0)
            out.append(dict(**z.fields(),name=name,supported=supported,regular=regular,orders=count,
                  runs=1,positions=24,correct=hits.sum(),axis_right=axis.sum(),signed=(hits-axis/2).sum(),
                  assigned=int(np.sum(a.max(1)==1))))
    return out

def summary(a,keys):
    fields=['runs','positions','correct','axis_right','signed','assigned']
    g=a.groupby(keys)
    t=g[fields].sum().join(g.person.nunique().rename('people'))
    d=a.groupby(keys+['person'])[fields].sum()
    for k in fields[2:]:
        avg=(100*d[k]/d.positions).groupby(level=keys)
        t['mean_pct_'+k]=avg.mean()
    return t.reset_index()

def run(base,correction,tmp,dest,workers):
    native()
    with ProcessPoolExecutor(workers) as pool:
        t=pd.DataFrame([row for part in pool.map(unit,jobs(base,correction)) for row in part])
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'orient.csv.gz',index=False)
    assert len(t)==5879*11
    key=['dataset','route','axis','name']
    s=summary(t,key);s.to_csv(dest/'total.csv',index=False)
    summary(t,key+['task','regular','supported']).to_csv(dest/'support.csv',index=False)
    out=[]
    for ds in ['Forenzo','Stieger']:
        a=t[(t.dataset==ds)&(t.axis=='2D')].groupby(['person','name']).correct.mean().unstack()*100/24
        out.extend([dict(dataset=ds,contrast='hybrid_minus_schedule',**describe(a.D_joint-a.D_schedule)),
                   dict(dataset=ds,contrast='withheld_minus_chance',**describe(a.D_held-25))])
    c=pd.DataFrame(out);c['holm']=holm(c.p);c.to_csv(dest/'primary.csv',index=False)
    print(c[['dataset','contrast','n','estimate','lo','hi','holm']].to_string(index=False))
    print(s[s.axis=='2D'].pivot(index=['dataset','route'],columns='name',values='mean_pct_correct').round(2).to_string())
    print(s[s.axis=='2D'].pivot(index=['dataset','route'],columns='name',values='mean_pct_axis_right').round(2).to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
