"""Literal finite-schedule validation of the random-rotation contact law."""
import numpy as np
from itertools import permutations,product
from math import factorial
from random_rotations import predict,distribution


def brute(d,m,k,g):
    """Enumerate both within-cycle permutations and joint held decisions."""
    b=d*m
    orders=np.asarray(list(permutations(range(b))),int)
    p=np.array(list(product(range(len(orders)),repeat=k)))
    layouts=orders[p]+b*np.arange(k)[None,:,None]
    held=np.array(list(product(range(k),repeat=b)))
    target=np.arange(0,b,m)
    mass=np.zeros((d+1,d*(m-1)+1));credit=0
    for s in range(0,len(layouts),100):
        cols=layouts[s:s+100]
        true=cols[:,:,target]
        n=len(cols)
        q=cols[:,held,np.arange(b)]
        train=np.zeros((n,len(held),k*b),bool)
        train[np.arange(n)[:,None,None,None],np.arange(len(held))[None,:,None,None],true[:,None,:,:]]=True
        train[np.arange(n)[:,None,None],np.arange(len(held))[None,:,None],q]=False
        score=~(g[q]&train[:,:,None,:]).any(-1).reshape(n,len(held),d,m)
        winners=score==score.max(-1,keepdims=True)
        correct=winners[:,:,:,0]/winners.sum(-1)
        credit+=correct.prod(-1).sum()
        np.add.at(mass,(score[:,:,:,0].sum(-1),score[:,:,:,1:].sum((-2,-1))),1.)
    n=len(held)*len(layouts)
    assert n==mass.sum()==factorial(b)**k*k**b
    return mass/n,credit/n,n


def verify():
    rng=np.random.default_rng(560)
    rows=[]
    for d,m,k,repeats in [(1,2,4,12),(1,3,3,8),(1,4,2,8),(2,2,2,8),(2,2,3,1)]:
        b=d*m;N=b*k
        local=np.abs(np.subtract.outer(np.arange(N)//b,np.arange(N)//b))<=1
        for i in range(repeats):
            a=np.triu(local&(rng.random((N,N))<rng.uniform(.05,.85)),1)
            x=a|a.T
            truth,actual,n=brute(d,m,k,x)
            theory=distribution(d,m,x)
            rec=predict(d,m,x)
            r=np.arange(m*d*k).reshape(k,b)
            shuffle=np.concatenate([rng.permutation(v)for v in r])
            changed=distribution(d,m,x[shuffle][:,shuffle])
            err=max(abs(actual-rec['rate']),np.max(abs(truth-theory)),np.max(abs(truth-changed)))
            if err>1.e-10:raise ValueError('failed exact count')
            rows.append(dict(axes=d,items=m,reps=k,cases=n,error=err))
    return rows


if __name__=='__main__':
    import pandas as pd
    from first_order import tab
    out=pd.DataFrame(verify())
    tab(560,'finite',out.groupby(['axes','items','reps']).agg(graphs=('error','size'),
         total=('cases','sum'),maximum=('error','max')).reset_index())
    print('graphs',len(out),'complete assignments',out.cases.sum(),'max error',out.error.max())
