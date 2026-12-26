"""S393. Recompute held-person transcript references inside circular shifts."""
import numpy as np
import pandas as pd
from itertools import product
from math import prod
from first_order import tab,BASE,ROOT
from script_transfer import BNCI,TU,FOLDER,adjust,hit


def query(d,keys,mask=None):
    shared=np.ones((len(d),len(d)),bool)
    for key in keys:
        k=pd.factorize(d[key])[0]
        shared &= k[:,None]==k
    p=d.person.to_numpy()
    shared &= p[:,None]!=p
    if mask=='other_number':
        x=d.number.to_numpy()
        shared &= x[:,None]!=x
    return shared


def predict_indices(q):
    """Groups of queries with the same allowed donors. Never give a query its own labels."""
    raw=np.packbits(q,axis=1)
    _,pos,inv=np.unique(raw,axis=0,return_index=True,return_inverse=True)
    return [(np.flatnonzero(inv==i),np.flatnonzero(q[j])) for i,j in enumerate(pos)]


def score(y,p,k,tests):
    n=len(y)
    a=np.zeros(n)
    for idx,donors in tests:
        if len(donors)==0:
            a+=p[idx].sum()/k
            continue
        v=y[:,donors].astype(np.int64)+np.arange(n)[:,None]*k
        votes=np.bincount(v.ravel(),minlength=n*k).reshape(n,k)
        good=votes==votes.max(1,keepdims=True)
        chosen=good[np.arange(n)[:,None],y[:,idx]]
        a+=np.sum(chosen*p[idx][None,:],axis=1)/good.sum(axis=1)
    return a


def shift_indices(sizes,seed):
    total=prod(map(int,sizes))
    if total<=10000:return np.array(list(product(*(range(int(n))for n in sizes)))),True
    rng=np.random.default_rng(seed)
    return np.vstack([np.zeros(len(sizes),int),rng.integers(sizes,size=(10000,len(sizes)))]),False


def run(tag,i):
    raw=pd.read_csv(FOLDER/(tag+'.csv')).sort_values(['person','number'])
    d=raw[raw.model=='first'].reset_index(drop=True)
    k=d.k.iloc[0]
    sizes=d.groupby('person').size().to_numpy()
    y=d.y.to_numpy(int)
    p=np.repeat(1./sizes,sizes)/len(sizes)
    assert np.isclose(p.sum(),1)
    shifts,complete=shift_indices(sizes,39300+i)
    grid=np.column_stack([a+(np.arange(n)+shifts[:,j,None])%n for j,(a,n) in
                  enumerate(zip(np.r_[0,sizes.cumsum()[:-1]],sizes))])
    ys=y[grid].astype(np.int16)
    result=[];cond=[]
    def record(name,x):
        ref=raw[raw.model==name]
        assert np.allclose(x[0],np.dot(p,ref.hit)),(name,x[0],np.dot(p,ref.hit))
        result.append(dict(tag=tag,model=name,exact=int(complete),n=len(x),persons=len(sizes),blocks=len(d),
                observed=x[0],mean=x.mean(),std=x.std(),lift=x[0]-x.mean(),tail=(x>=x[0]-1e-10).mean()))
    t=np.arange(len(d))
    for m in ('first','first_axis','order'):
        pr=raw[raw.model==m][['p'+str(j)for j in range(k)]].to_numpy()
        res=np.concatenate([np.sum(pr[t,w]*p,axis=1)for w in np.array_split(ys,1+len(ys)//256)])
        record(m,res)
    for model,keys in [('ordinal',['number']),('same_script',['sequence'])]:
        q=query(d,keys)
        record(model,score(ys,p,k,predict_indices(q)))
    for kind,keys,extra in [('order',['sequence'],None),('conditional',['sequence','number'],None),
                            ('other_position',['sequence'],'other_number')]:
        q=query(d,keys,extra)
        r=query(d,['number'])
        inds=np.flatnonzero(q.any(1))
        def temp(a):
            return np.asarray([hit(y[a[j]].tolist(),y[j]) for j in inds])
        x=temp(q);base=temp(r)
        jj=np.isfinite(base)
        share=float(p[inds].sum())
        cond.append(dict(tag=tag,observer=kind,blocks=len(d),supported=len(inds),people=d.person.iloc[inds].nunique(),
            subject_coverage=share,hit_if_supported=np.mean(x) if len(x)else np.nan,
            common=int(jj.sum()),hit_common=x[jj].mean()if jj.any()else np.nan,
            ordinal_common=base[jj].mean()if jj.any()else np.nan,
            delta=(x[jj]-base[jj]).mean()if jj.any()else np.nan))
    return result,cond


def main():
    rows=[];contrast=[]
    for i,tag in enumerate(BNCI+TU):
        a,b=run(tag,i)
        rows.extend(a);contrast.extend(b)
    q=pd.DataFrame(rows)
    q['holm']=adjust(q['tail'].to_numpy())
    assert len(q)==45
    tab(393,'dependency',q.to_dict('records'));tab(393,'conditional',contrast)
    print(q[q.holm<=.05][['tag','model','observed','mean','holm']].round(5).to_string(index=False))


if __name__=='__main__':main()
