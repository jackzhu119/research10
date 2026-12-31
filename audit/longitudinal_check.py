"""S737. Independent risk and integer count audit, no new outcome fitting decisions."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import combinations
from math import factorial
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.covariance import oas
from longitudinal_source import PEOPLE,JOBS,VISITS,path,KEYS,name,tab,digest,BASE,ROOT
from longitudinal_fit import file,verify
from longitudinal_score import OUT

PAIRS=list(combinations(range(8),2))
TRIPLE=list(combinations(range(8),3))


def transform(x,p):
    # Subtract before centering. Fitted models use only specified sites.
    if len(p)==2:
        d=x[:,p[0]]-x[:,p[1]]
        return d-d.mean(1)[:,None]
    d=x[:,p]
    d-=d.mean(1,keepdims=True)
    return (d-d.mean(2,keepdims=True)).reshape(len(d),-1)


def training(x,y):
    a=x[~y].mean(0);b=x[y].mean(0)
    cov,_=oas(x-np.where(y[:,None],b,a),assume_centered=True)
    beta=np.linalg.solve(cov,b-a)
    return beta,-np.dot((a+b)/2,beta)


def estimate(x,y,f):
    heads=[];m=0
    for t in f:
        for fold in range(5):
            use=t==fold
            w,b=training(x[~use],y[~use])
            score=x[use]@w+b
            z=y[use]
            m+=1
            n=int(z.sum())
            heads.append((rankdata(score)[z].sum()-n*(n+1)/2)/(n*(len(z)-n)))
    assert m==40
    return float(np.mean(heads))


def official(beta,x,f,y):
    w,b=beta
    # Independent object readout: occurrence labels define the objective.
    u=(x@w+b).reshape(50,-1)
    z=np.column_stack([u[f==j].reshape(50,-1).sum(1)for j in range(8)])
    assert (np.partition(z,-2,axis=1)[:,-1]-np.partition(z,-2,axis=1)[:,-2]>1e-12).all()
    return (np.argmax(z,axis=1)==y).astype(int)


def split():
    # BCIAUT commands are contiguous, 20 equally long training blocks.
    return np.array([np.repeat(np.random.default_rng([734,i]).permutation(
                     np.tile(np.arange(5),4)),80)for i in range(8)])


def load(job):
    p,v=job
    with np.load(path(p,v))as d:
        x=d['x'];y=d['y'].astype(bool)
        assert np.array_equal(d['command'],np.repeat(np.arange(20),80))
    with np.load(path(p,v,'test'))as q:z=q['x'];c=q['flash'].reshape(50,-1)
    with np.load(KEYS/name(p,v))as h:truth=h['test_object']
    return x,y,z,c,truth


def policy(values):
    a=np.abs(values-values.max())<=1.e-12
    return a/a.sum()


def person(p):
    errors=[];max_st=[];total=check=0;candidates=0
    original=None
    for v in VISITS:
        x,y,z,c,truth=load((p,v));f=split()
        def predict(a):
            return official(training(transform(x,a),y),transform(z,a),c,truth)
        refit=[];cv=[]
        beta=[]
        for a in PAIRS:
            m=transform(x,a)
            cv.append(estimate(m,y,f))
            beta.append(training(m,y))
            refit.append(official(beta[-1],transform(z,a),c,truth))
        rank=np.array(cv)
        if original is None:original=beta
        reuse=[official(h,transform(z,a),c,truth)for a,h in zip(PAIRS,original)]
        triples=[predict(a)for a in TRIPLE]
        dense=predict(tuple(range(8)))
        votes=np.stack(reuse+refit+triples+[dense])
        with np.load(OUT/name(p,v))as data:
            np.testing.assert_array_equal(data['hit'],votes)
        total+=votes.size
        assert (policy(rank)>0).sum()==1
        core=PAIRS[int(np.argmax(rank))]
        options=[core+(s,)for s in range(8)if s not in core]
        cv3=np.array([estimate(transform(x,a),y,f)for a in options])
        survive=np.array([[rank[PAIRS.index(tuple(sorted(r)))]for r in combinations(a,2)]for a in options])
        q=np.stack([policy(survive.min(1)),policy(cv3),np.full(len(options),1/len(options)),policy(survive.mean(1))])
        with np.load(file(p,v))as g:
            errors.append(np.max(abs(rank-g['rank'])))
            max_st.append(np.max(abs(cv3-g['cv'])))
            np.testing.assert_array_equal(policy(rank),g['choice'])
            np.testing.assert_array_equal(options,g['triples'])
            np.testing.assert_allclose(g['probability'],q,rtol=0,atol=1.e-12)
        check+=1;candidates+=len(options)
    assert max(errors+max_st)<1.e-10
    return dict(records=check,pair_cv=40*28*check,triple_cv=40*candidates,
        final_refits=85*check,object_credits=total,pair_cv_difference=max(errors),
        triple_cv_difference=max(max_st),policy_mismatches=0,credit_mismatches=0)


def histogram(x,collapsed):
    """Two ways of counting bijections at every possible sum of credits."""
    n=len(x)
    if collapsed:
        # Count repeated site configurations once and then expand to identities.
        # A full score-column equality can also arise by coincidence.
        scores,d=np.unique(x,axis=1,return_counts=True)
    else:scores,d=x,np.ones(n,dtype=int)
    low=scores.min(1);offset=int(low.sum())
    scores=scores-low[:,None]
    states={tuple(0 for _ in d):np.ones(1,np.int64)}
    length=1
    for i in range(n):
        length+=int(scores[i].max())
        fresh={}
        for counts,row in states.items():
            for j,k in enumerate(counts):
                if k==d[j]:continue
                c=counts[:j]+(k+1,)+counts[j+1:]
                if c not in fresh:fresh[c]=np.zeros(length,np.int64)
                v=scores[i,j]
                # Every remaining original identity gives the same edge.
                if collapsed:fresh[c][v:v+len(row)]+=(d[j]-k)*row
                else:fresh[c][v:v+len(row)]+=row
        assert sum(int(r.sum())for r in fresh.values())==factorial(n)//factorial(n-i-1)
        states=fresh
    return np.r_[np.zeros(offset,np.int64),states[tuple(d)]]


def permutation():
    with np.load(OUT/'paired.npz')as d:
        s=d['cross']
        x=np.rint(300*s).astype(np.int64)
        np.testing.assert_allclose(300*s,x,rtol=0,atol=1.e-10)
        trial=int(np.sum(d['null']>=np.mean(d['subject'])-1.e-12))
    # Rebuild the integer table from hit histories and source choices.
    a=[];b=[]
    for p in PEOPLE:
        with np.load(OUT/name(p,1))as d:
            assert np.max(d['policy'])==1.
            a.append(np.argmax(d['policy']))
        counts=np.zeros(28)
        for v in VISITS[1:]:
            with np.load(OUT/name(p,v))as d:counts+=d['hit'][28:56].sum(1)
        b.append(counts)
    np.testing.assert_array_equal(x,np.stack(b)[:,a])
    n=len(PEOPLE)
    assert factorial(n)<2**63
    h=histogram(x,False);k=histogram(x,True)
    np.testing.assert_array_equal(h,k)
    N=factorial(n);assert h.sum()==N
    total=sum(int(c)*i for i,c in enumerate(h))
    sq=sum(int(c)*i*i for i,c in enumerate(h))
    assert total*n==N*int(x.sum())
    rest=x.sum()-x.sum(0)[None,:]-x.sum(1)[:,None]+x
    assert sq*n*(n-1)==N*int((n-1)*(x*x).sum()+(x*rest).sum())
    observed=int(np.trace(x));tail=int(h[observed:].sum())
    return dict(people=n,assignments=N,distinct_pairs=len(set(a)),observed=observed,
           total_commands=n*300,expected=total/N,at_least=tail,equal=int(h[observed]),
           exact_p=tail/N,permuted_trials=99999,random_hits=trial,plus_one_p=(trial+1)/100000)


def main():
    verify()
    assert digest(list(OUT.glob('*.npz')))==pd.read_csv(ROOT/'results/S734/test_seal.csv').to_dict('records')[0]
    r=permutation();print(r,flush=True);tab(737,'reassignment',[r])
    with ProcessPoolExecutor(3)as pool:
        df=pd.DataFrame(pool.map(person,PEOPLE))
    v={k:(x.max()if k.endswith('difference')else x.sum())for k,x in df.items()}
    tab(737,'readout',[v]);print(v)


if __name__=='__main__':main()
