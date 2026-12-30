"""S733: external order control and exact expectation over protected folds."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from longitudinal_source import (PEOPLE,JOBS,VISITS,DATA,name,KEYS,preflight,digest,
                                BASE,ROOT,save,tab)
from command_gain import learn,predict,credit,NAMES
from conditional_schedule import schedules,partitions,file
from fold_counterbalance import forecast,allocate,assess,simplex
from position_plan import assign
from counter_schedule import encode

OUT=BASE/'s733controls'


def original():
    truth=[];first=[]
    for p,v in JOBS:
        with np.load(KEYS/name(p,v))as d:
            y=d['test_object'];slot=d['test_flash'].reshape(50,-1)
        assert y.shape==(50,)and slot.shape[1]%8==0
        truth.append(y);first.append(slot[:,0])
    y=np.stack(truth).reshape(len(PEOPLE),7,50)
    a=np.stack(first).reshape(y.shape)
    return y,a


def entries(y):
    for i,meta,x,b in schedules():
        for f in partitions(len(x)):
            k=len(set(f));p=file(i,k)
            seals=pd.read_csv(ROOT/'results/S731/seal.csv')
            v=seals[(seals.panel==meta['panel'])&(seals.phase==meta['phase'])&
                    (seals.unit==meta['unit'])&(seals.folds==k)].iloc[0]
            assert digest([p])==dict(files=v.files,size=v['size'],sha256=v.sha256)
            with np.load(p)as q:
                plan=q['evaluation'];np.testing.assert_array_equal(q['folds'],f)
            yield meta,x,b,f,plan
    for j in VISITS:
        x=y[:,j-1,:]
        b=assign(x,[733,j,0])
        for f in partitions(len(x)):
            k=len(set(f))
            plan=allocate(x,f,[733,j,k])
            save(OUT/f'visit_{j}_{k}.npz',assigned=plan,global_plan=b,fold=f)
            yield dict(panel='BCIAUT',unit='item',phase=j),x,b,f,plan


def lock():
    preflight()
    y,a=original()
    for meta,x,b,f,plan in entries(y):
        np.testing.assert_array_equal(np.sort(x),np.sort(plan))
        np.testing.assert_array_equal(np.sort(x),np.sort(b))
    u,h,t=np.indices(y.shape).reshape(3,-1)
    rows=[]
    for r in [0,1]:
        ref=(u%2)==r
        x=y.ravel()[ref]
        first=np.eye(8,dtype=int)[a.ravel()]
        win,rank=learn(u[ref],h[ref],t[ref],x,first[ref])
        z,s=predict(u[ref],h[ref],t[ref],x,u[~ref],h[~ref],t[~ref],first[~ref])
        assert s.all() and len(z)==2450
        np.testing.assert_allclose(z.sum(2),1.)
        save(OUT/f'competitor{r}.npz',index=np.flatnonzero(~ref),predictions=z,rule=win)
        rows.append(dict(reverse=r,reference=7,held=7,commands=len(z),rule=NAMES[win],
                         **dict(zip(NAMES,rank))))
    tab(733,'training',rows)
    seal=digest(list(OUT.glob('*.npz')))
    assert seal['files']==16
    tab(733,'seal',[seal])
    print('Sealed S733 choices and prospective layouts',seal['files'])


def verify():
    preflight()
    assert digest(list(OUT.glob('*.npz')))==pd.read_csv(ROOT/'results/S733/seal.csv').to_dict('records')[0]


def conditional(items,f):
    _,z=encode(items)
    n,L=z.shape
    ind=np.eye(z.max()+1)[z];prior=ind.mean(1)
    result=dict(known_prior_brier=(1-(prior**2).sum(1)).mean(),
                known_prior_credit=prior.max(1).mean())
    comparisons=0;largest=0.
    for j in set(f):
        mask=f==j
        train=ind[~mask]
        support=ind[mask]
        count=support.sum(0);hist=count.sum(0)/L
        peer=train.mean(0)
        reflected=simplex(2*peer.mean(0)-peer)
        # These use training labels only. The predictions stay fixed while the
        # corresponding test block rotates. Evaluate *all* rotations.
        rolled=np.stack([np.roll(count,t,axis=0)for t in range(L)])
        for tag,q in [('peer',peer),('reflected',reflected)]:
            ties=q>=q.max(1,keepdims=True)-1.e-12
            score=ties/ties.sum(1,keepdims=True)
            brier=mask.sum()*(L+np.sum(q*q))-2*np.einsum('stk,tk->s',rolled,q)
            hit=np.einsum('stk,tk->s',rolled,score)
            analytical=np.array([mask.sum()*(L+np.sum(q*q))-2*hist@q.sum(0),hist@score.sum(0)])
            empirical=np.array([brier.mean(),hit.mean()])
            largest=max(largest,np.max(np.abs(empirical-analytical))/(L*mask.sum()))
            comparisons+=2*L
            for metric,val in zip(('brier','credit'),empirical):
                key=tag+'_'+metric
                result[key]=result.get(key,0.)+val/z.size
    for tag in ['peer','reflected']:
        assert result[tag+'_brier']>=result['known_prior_brier']-1.e-12
        assert result[tag+'_credit']<=result['known_prior_credit']+1.e-12
    assert largest<1.e-11
    return dict(**result,scalar_checks=comparisons,max_error=largest)


def evaluate():
    verify()
    rows=[];external=[]
    for meta,x,b,f,plan in entries(original()[0]):
        r=conditional(plan,f)
        rows.append(dict(**meta,people=len(x),slots=x.shape[1],folds=len(set(f)),**r))
        if meta['panel']=='BCIAUT':
            predicted=forecast(x,f)
            for mode,assignment in [('recorded',x),('prospective_global',b)]:
                s=assess(assignment,f)
                external.append(dict(**meta,mode=mode,**predicted,**s))
    assert len(rows)==74 and len(external)==28
    tab(733,'expectations',rows)
    tab(733,'directions',external)
    print('Conditional rotation checks',sum(r['scalar_checks']for r in rows),
          'max error',max(r['max_error']for r in rows))
    d=pd.DataFrame(external)
    print(d.groupby(['mode',d.folds==14])[['prior_credit','peer_credit','reflected_credit','peer_gain','reflected_gain']].mean().round(5).to_string())


if __name__=='__main__':dict(lock=lock,evaluate=evaluate)[sys.argv[1]]()
