"""S731. Preserve original quotas, verify prior globally balanced designs.
The experiment studies new allocations. It never scores an EEG window.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from first_order import tab,ROOT,BASE
from rotation_decomposition import save
from typing_packets import digest
from counter_schedule import encode,hist,references,observed,xlog
from fold_counterbalance import allocate,forecast,assess
from slot_assessment import jobs
OUT=BASE/'s731planned'


def trusted(n):
    return {(r.panel,r.unit,r.phase):dict(files=r.files,size=r.size,sha256=r.sha256)
            for r in pd.read_csv(ROOT/f'results/S{n}/seal.csv').itertuples()}


def schedules():
    records=trusted(651);extra=trusted(657)
    for i,(g,u,p,split,a,b) in enumerate(jobs()):
        k=g,u,p
        if split=='held_people':
            f=BASE/'s651schedule'/f'{g}_{u}_{p}.npz'
            assert digest([f])==records[k]
            x=np.empty((len(a)+len(b),*a.shape[1:]),a.dtype)
            x[::2]=a;x[1::2]=b
            with np.load(f)as q:y=q['balanced']
            _,v=encode(np.concatenate([x,y]))
            x,y=np.split(v,2)
        else:
            f=BASE/'s657risk'/f'{g}_{u}_{p}.npz'
            assert digest([f])==extra[k]
            with np.load(f)as q:
                x=q['actual'];y=q['balanced']
            _,v=encode(np.concatenate([b,b]))
            np.testing.assert_array_equal(encode(x)[1],v[:len(x)])
            _,v=encode(np.concatenate([x,y]))
            x,y=np.split(v,2)
        np.testing.assert_array_equal(np.sort(x,1),np.sort(y,1))
        h=hist(y.T)
        assert np.ptp(h,axis=0).max()<=1
        yield i,dict(panel=g,unit=u,phase=p),x,y


def partitions(n):
    assert n>=5
    for k in (n,5):yield np.arange(n)%k


def file(i,k):
    return OUT/f'layout_{i:02d}_{k}.npz'


def seal():
    rows=[];checks=[]
    for i,header,x,global_plan in schedules():
        n,L=x.shape
        baseline=references(x)
        for f in partitions(n):
            k=int(f.max())+1
            z=forecast(x,f)
            b=allocate(x,f,[731,i,k])
            np.testing.assert_array_equal(np.sort(x,axis=1),np.sort(b,axis=1))
            # Independent derivation for both endpoints.
            assert abs(z['global_bits']-baseline['min_information'])<1.e-11
            assert abs(z['independent_bits']-baseline['independent_information'])<1.e-11
            for j in range(k):
                v=b[f==j]
                c=np.stack([(v==q).sum(0) for q in np.unique(v)])
                assert np.ptp(c,axis=1).max()<=1
            out=file(i,k)
            save(out,evaluation=b,folds=f)
            rows.append(dict(**header,**z))
            checks.append(dict(**header,folds=k,**digest([out])))
    assert len(rows)==60
    tab(731,'forecasts',rows)
    tab(731,'seal',checks)
    print('Verified S649/S651/S657, sealed',len(rows),'allocations')


def resample(plan,folds,seed,reps=50000):
    # Independent from the convolution. One randomly named slot is enough
    # for the expectation of the slot-averaged additive objective.
    cases=np.unique(folds)
    n,L=plan.shape;K=int(plan.max())+1
    rng=np.random.default_rng(seed)
    a=np.zeros((reps,K),int)
    cols=np.arange(K)
    for j in cases:
        counts=(plan[folds==j,:,None]==cols).sum(0)
        a+=counts[rng.integers(L,size=reps)]
    mu=np.bincount(plan.ravel(),minlength=K)/L
    v=((a-mu)**2).sum(1)
    info=(xlog(a).sum(1)-xlog(mu).sum())/n
    out=dict(draws=reps)
    for name,t in zip(('v','bits'),(v,info)):
        out[name+'_mean']=t.mean()
        out[name+'_se']=np.std(t,ddof=1)/np.sqrt(reps)
    return out


def evaluate():
    rows=[];checks=[]
    s=pd.read_csv(ROOT/'results/S731/seal.csv').to_dict('records')
    for i,header,x,b in schedules():
        n,L=x.shape
        for f in partitions(n):
            k=int(f.max())+1;out=file(i,k)
            assert dict(**header,folds=k,**digest([out]))==s.pop(0)
            with np.load(out)as z:
                y=z['evaluation'];np.testing.assert_array_equal(f,z['folds'])
            z=forecast(x,f)
            q=assess(b,f,global_slope=z['global_slope'])
            assert abs(q['V']-z['global_v'])<1.e-10
            assert q['Z']+1.e-10>=z['protected_v']
            assert q['before_projection']+1.e-10>=z['global_brier_bound']
            if k==n:assert abs(q['before_projection']-z['global_brier_bound'])<1.e-10
            h=assess(y,f)
            assert abs(h['Z']-z['protected_v'])<1.e-10
            rows.append(dict(**header,people=n,slots=L,folds=k,bound=z['global_brier_bound'],
                             **q,example_protected_v=h['V'],example_protected_bits=observed(y)['information']))
            w=resample(y,f,[731,i,k,1])
            for var in ['v','bits']:
                delta=w[var+'_mean']-z['protected_'+var]
                w[var+'_error']=delta
                assert abs(delta)<1.e-10+7*w[var+'_se']
            checks.append(dict(**header,folds=k,**w))
    assert not s and len(rows)==60
    tab(731,'globally_balanced',rows);tab(731,'verification',checks)
    df=pd.DataFrame(rows)
    for kind,d in df.groupby(df.folds==df.people):
        print('LOO'if kind else'5-fold',len(d),'positive bounds',sum(d.bound>0),
              'training reflection gain',sum(d.reflected_gain>1.e-10),
              'negative',sum(d.reflected_gain< -1.e-10))
        print(d[(d.unit.isin(['item','prefix']))&(~d.panel.isin(['cb','comb','rc']))][[
            'panel','phase','bound','prior_credit','public_credit','reflected_credit','reflected_gain'
        ]].round(6).to_string(index=False))


if __name__=='__main__':dict(seal=seal,evaluate=evaluate)[sys.argv[1]]()
