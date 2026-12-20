"""S102. Decode sample resets from stop times after eliminating unknown entry gains."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from repr_blocks import READERS,jobs
from memory_boundary import law
from contact_fast import native
from cursor import binding
from exit_balance import paths
from reset_path import history,select
from reset_eval import check_position
from clock_code import PATHS,infer

def bank(a,rule):
    h={r:history(a,rule,r) for r in (1,2,3)}
    z2=h[2];z3=h[3]
    models=[h[1],z2.parameter(h[1]),z2,z3.parameter(h[1]),z3.parameter(h[2]),z3]
    # Distinct post-boundary records for each transition history.
    ind={2:np.array([0,0,1,1]),3:np.array([0,3,2,4])}
    records=[];able=[];two=[];slots=[];rows=[];active=[]
    prev=0
    for r,fresh,zz in [(2,z2,2),(3,z3,5)]:
        idx=np.flatnonzero(a.run==r)
        prior=0 if r==2 or prev==0 else 2
        param=1 if r==2 else (3 if prior==0 else 4)
        choices={'C':prior,'P':param,'Z':zz}
        pred=np.stack([m.predict(idx) if j<=zz else np.full((len(idx),2),-1,int)
                        for j,m in enumerate(models)],1)
        _,chosen=select(a.n[idx[:2]],{k:pred[:2,v,1] for k,v in choices.items()})
        two.append(pred[:,choices[chosen]])
        if r==2:prev=0 if chosen=='C' else 2
        # The reset alternatives do not require any unknown entry parameters after
        # each relevant buffer has at least one sample and positive variance.
        populated=(~fresh.empty[idx]&np.isfinite(fresh.sd[idx])).all(1)
        assert all(np.isfinite(models[k].sd[idx[populated]]).all() for k in ind[r])
        path_predictions=pred[:,ind[r]].copy()
        ids=np.tile(ind[r],(len(idx),1))
        # Singular hypothetical states cannot issue contact predictions; revert
        # to the always-observed full carry when this occurs outside support.
        for j,k in enumerate(ind[r]):
            bad=~np.isfinite(models[k].sd[idx]).all(1)
            if bad.any():
                assert not populated[bad].any()
                path_predictions[bad,j]=pred[bad,0];ids[bad,j]=0
        slots.extend(range(1,len(idx)+1));rows.append(idx)
        records.append(path_predictions);able.append(populated);active.append(ids)
    return (np.concatenate(rows),np.array(slots),np.concatenate(able),np.concatenate(records),
            np.concatenate(two),models,np.concatenate(active))

def score(base,b):
    rep,rule=law(b)
    a=b.project(rep)
    ix,slot,support,pred,old,models,index=bank(a,rule)
    m=np.arange(len(ix))
    choice,tied,d,e,cert=infer(pred[:,:,1],a.n[ix],support)
    at=np.flatnonzero((a.run[ix]==3)&(slot>=14))[0]
    frozen=choice[at]
    joint=np.column_stack([b.actual[ix],a.n[ix]])
    val=(pred==joint[:,None,:]).all(-1)
    exact=val[m,choice[:-1]];carry=val[:,0];two=np.all(old==joint,axis=1)
    current=index[m,choice[:-1]]
    changed=(current!=0)
    totals=dict(coords=0,ref_match=0,fit_match=0)
    # Positions and attained sides are only opened for scoring.
    if b.dataset=='Stieger' and changed.any():
        raw=paths(base,b,True)
        for k in np.unique(current[changed]):
            pos=ix[current==k]
            obs=2047.5+np.concatenate([raw[i][1:] for i in pos])
            totals['coords']+=obs.size
            for j,key in ((0,'ref_match'),(k,'fit_match')):
                totals[key]+=check_position(a.n[pos],obs,models[j].normalized(pos))
    full_time=pred[m,choice[:-1],1]==a.n[ix]
    out=[]
    for name,keep in [('all',m>=0),('held',slot>2),('populated',support),('unpopulated',~support)]:
        def add(y):return y[keep].sum()
        out.append(dict(**b.meta(),scope=name,events=keep.sum(),carry=add(carry),two=add(two),online=add(exact),
            clock=add(full_time),fixes=add(exact&~carry),losses=add(~exact&carry),rescued=add(exact&~two),
            new_errors=add(~exact&two),after_fit=add(val[:,choice[-1]]),changed=add(changed),
            **(totals if name=='all' else dict(coords=0,ref_match=0,fit_match=0))))
    label=[]
    for when,i in [('prefix',at),('end',len(m))]:
        k=choice[i];suffix=m>=i
        result=val[:,k];correct=result&suffix
        label.append(dict(**b.meta(),when=when,chosen=PATHS[k],ties=tied[i].sum(),certified=cert[i],
                    distance=d[i],error=e[i],support=support[:i].sum(),blocks=1,test=suffix.sum(),exact=correct.sum(),
                    baseline=(carry&suffix).sum(),fix=(correct&~carry).sum(),loss=(suffix&~result&carry).sum(),
                    unique=tied[i].sum()==1,same_winner=k==choice[-1],still_min=tied[-1,k]))
    return out,label

def unit(job):
    base,ds,p,*corr=job
    return [score(base,b) for b in READERS[ds](base,p,*corr) if b.cap==151]

def run(base,overlay,tmp,dest,nworkers):
    native();binding()
    task=[(*j,overlay) if j[1]=='Stieger' else j for j in jobs(base) if j[1]!='Wang']
    with ProcessPoolExecutor(nworkers) as pool:results=[x for parts in pool.map(unit,task) for x in parts]
    t,c=[pd.DataFrame([r for rows in side for r in rows]) for side in zip(*results,strict=True)]
    assert np.array_equal(t.online,t.carry+t.fixes-t.losses)
    assert np.array_equal(t.online,t.two+t.rescued-t.new_errors)
    assert c[c.certified].unique.all() and (c[c.when=='prefix'].test>0).all()
    tmp.mkdir(exist_ok=True,parents=True);dest.mkdir(exist_ok=True,parents=True)
    t.to_csv(tmp/'causal.csv.gz',index=False);c.to_csv(tmp/'certificate.csv.gz',index=False)
    by=['dataset','scope']
    fields=list(t.columns[t.columns.get_loc('events'):])
    for key,cols in [('total',by),('tasks',by+['axis','task'])]:
        z=t.groupby(cols)
        z[fields].sum().join(z.person.nunique().rename('people')).reset_index().to_csv(dest/(key+'.csv'),index=False)
    for key,cols in [('certificate',['dataset','when','certified','unique','chosen']),
                     ('distance',['dataset','when','distance','error'])]:
        z=c.groupby(cols)
        fields=['blocks','test','exact','baseline','fix','loss','support','same_winner','still_min']
        z[fields].sum().join(z.person.nunique().rename('people')).reset_index().to_csv(dest/(key+'.csv'),index=False)
    print(t.groupby(by)[['events','carry','two','online','after_fit','fixes','losses','coords','ref_match','fit_match']].sum().to_string())
    print(c.groupby(['dataset','when','certified','unique'])[['blocks','test','exact','baseline','fix','loss','still_min']].sum().to_string())
if __name__=='__main__':run(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
