"""S707: precompute complete-block leakage laws and test on real physical keys."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np,pandas as pd
from first_order import BASE,ROOT,tab
from rotation_decomposition import save
from typing_packets import digest
from minimum_exposure import (name,F,OUT,STABLE,ALL,record,check,block_view,check_keys)
from round_balance import balanced,intact,assign,stable_floor
from repeated_slots import expected,keys,lookup,order
from count_ledger import pairs,rate
from temporal_folds import contact

PRED=BASE/'s707forecasts'
EVAL=BASE/'s707tests'
DRAW=128


def file(root,job):return root/name(job).name


def forecasts(q):
    B,R,n,k=map(int,q)
    caps=balanced(B*R,F)
    levels=np.array([list(map(float,expected(B,R,n,k,c*k,c*(n-k),'round')))for c in caps])
    minimum=np.array([list(map(float,stable_floor(R,c)))for c in caps])
    return np.stack([levels,minimum])


def freeze():
    assert digest([name(key)for key in ALL])==pd.read_csv(ROOT/'results/S706/plans.csv').iloc[0].to_dict()
    rows=[]
    # No stimulus identities, labels, signals, or scores in this stage.
    for key in STABLE:
        with np.load(name(key))as z:
            vec=z['length'];n=int(z['n']);k=int(z['k'])
        assert np.ptp(vec)==0 and vec[0]>3
        B=len(vec);R=int(vec[0])
        q=np.array([[B,r,n,k]for r in [1,2,3,R]])
        v=np.stack([forecasts(row)for row in q])
        save(file(PRED,key),shape=q,forecast=v)
        for (b,r,n,k),a in zip(q,v):
            d=a.mean(axis=1)
            rows.append(dict(dataset=key[0],n=n,k=k,blocks=b,repeats=r,coverage=d[0,0],auc=d[0,1],
                             min_coverage=d[1,0],min_auc=d[1,1]))
    m=pd.DataFrame(rows)
    for col in ['coverage','auc','min_coverage','min_auc']:
        assert m.groupby(['dataset','n','k','blocks','repeats'])[col].nunique().max()==1
    tab(707,'advance',m.drop_duplicates())
    tab(707,'seal',[digest([file(PRED,key)for key in STABLE])])
    print(len(STABLE),len(m),len(m.drop_duplicates()))


def test_one(a,f,target,j):
    b,c,y,n,k=a['block'],a['code'],a['y'],a['n'],a['k']
    batch=keys(b,c)
    # Use only training roles for each test key and a fixed middle rank
    # when the key is absent. Only {0, prevalence, 1} are possible.
    L=int(batch.max())+1
    exposed=[];auc=[]
    for z in range(F):
        test=f==z;held=batch[test]
        counts=np.bincount(batch[~test],minlength=L)[held]
        pos=np.bincount(batch[(~test)&(y==1)],minlength=L)[held]
        assert ((pos==0)|(pos==counts)).all()
        pred=np.where(counts>0,np.where(pos==0,0,2),1)
        v=y[test]
        assert (v[pred!=1]==pred[pred!=1]//2).all()
        u=int(((pred==1)&(v==1)).sum());w=int(((pred==1)&(v==0)).sum())
        exposed.append(1-(u+w)/len(v))
        total=int(v.sum())*int((1-v).sum())
        auc.append(1-u*w/(2*total))
        # Independent exact W/U calculation from a masked training role ledger.
        if j==0:
            num,den,h=lookup(np.where(test,-1,y),batch,n,k)
            np.testing.assert_array_equal(counts,h)
            s=order(num,den)
        else:s=pred
        val=pairs(v,s,np.zeros(len(v),int))
        assert val.tolist()==[total,total-u*w,u*w]
        assert auc[-1]+1.e-14>=target[z,1]and exposed[-1]+1.e-14>=target[z,0]
    return np.column_stack([exposed,auc])


def evaluate(job):
    ix,key=job
    a=record(key);b,lengths=block_view(a)
    with np.load(file(PRED,key))as z:q=z['shape'];v=z['forecast']
    rows=[];ledgers={};plans={}
    for (B,R,n,k),target in zip(q,v):
        B,R,n,k=map(int,(B,R,n,k))
        choose=np.flatnonzero(np.arange(len(b))%lengths[0]<R)
        h=balanced(B*R,F)
        data={w:a[w].reshape(-1,n)[choose].ravel()for w in ['block','code','y','tick','run']}
        data.update(n=n,k=k)
        assert data['block'].size==B*R*n
        assert (np.sort(data['code'].reshape(-1,n))==np.arange(n)).all()
        # No-split control computed before evaluating random plans.
        plan=intact([R]*B,F,707)
        block=np.repeat(assign(data['block'][::n],plan),n)
        hit,level,stable=check_keys(data,block)
        assert stable and not hit.any()and np.all(level==.5)
        assert contact(data['run'],data['tick'],block,int(a['width']))[1]==0
        c=[];draws=[]
        base=np.repeat(np.arange(F,dtype=np.int8),h)
        for j in range(DRAW):
            f=np.random.default_rng(np.random.SeedSequence([707,ix,R,j])).permutation(base)
            draws.append(f)
            v0=test_one(data,np.repeat(f,n),target[1],j)
            c.append(v0)
        s=np.array(c)
        ld=s.mean((0,1))
        diff=ld-target[0].mean(0)
        ledgers['value'+str(R)]=s;plans['fold'+str(R)]=np.stack(draws)
        rows.append(dict(dataset=key[0],person=key[1],n=n,blocks=B,repeats=R,
                   predicted=target[0,:,1].mean(),observed=ld[1],coverage=ld[0],
                   min_coverage=target[1,:,0].mean(),min_auc=target[1,:,1].mean(),safe_auc=level.mean(),
                   delta=diff[1],cover_delta=diff[0],mae=abs(diff[1]),max_dev=max(abs(s.mean(1)[:,1]-target[0,:,1].mean())),
                   draws=DRAW,tests=F*DRAW))
    save(file(EVAL,key),**ledgers,**plans)
    return rows


def assess():
    check()
    assert digest([file(PRED,key)for key in STABLE])==pd.read_csv(ROOT/'results/S707/seal.csv').iloc[0].to_dict()
    with ProcessPoolExecutor(4)as pool:
        t=pd.DataFrame([r for cases in pool.map(evaluate,enumerate(STABLE))for r in cases])
    assert len(t)==88*4 and t.tests.sum()==225280
    t.to_csv(EVAL/'cases.csv',index=False,float_format='%.17g')
    a=t.groupby(['dataset','n','blocks','repeats']).agg(people=('person','nunique'),sessions=('person','size'),
       draws=('draws','sum'),folds=('tests','sum'),forecast=('predicted','mean'),observed=('observed','mean'),
       error=('delta','mean'),session_mae=('mae','mean'),coverage=('coverage','mean'),
       coverage_error=('cover_delta','mean'),min_coverage=('min_coverage','mean'),
       min_auc=('min_auc','mean'),safe_auc=('safe_auc','mean'),max_draw_error=('max_dev','max')).reset_index()
    tab(707,'validation',a)
    tab(707,'scores',[digest([file(EVAL,key)for key in STABLE])])
    print(a[['dataset','n','repeats','forecast','observed','min_auc','safe_auc']].to_string(index=False))


if __name__=='__main__':{'freeze':freeze,'assess':assess}[sys.argv[1]]()
