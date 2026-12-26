"""S370. Third spectral moment on fixed panels, no random item sampling.

Six distinct panels estimate tr(S^3) by all assignments of panels to
the six slots. Separate their fifteen pair partitions; each oriented
pair is the cross covariance C_ab. Averaging orientations replaces C by
its symmetric part. The trace of a product of three symmetric matrices is
invariant under the six permutations by transpose and cyclic invariance.
This gives a direct held target without estimating any noise model.

All d=6 contractions with centered inputs have no singleton row.
A three-node graph with three edges therefore consists of cycles.
On triangles contract on the feature side, otherwise at most two
linked row indices are needed. For n items and p features this uses
O(n^2*p+n*p^2+p^3) time per pair and quadratic memory. Symmetric
stimulus designs can produce a signed estimate. Center before applying.
"""
from itertools import combinations,permutations
from math import prod
from functools import lru_cache
from collections import Counter
import numpy as np
import pandas as pd
from measure_source import BASE,ROOT
from orbit_spectrum import dataset
from orbit_lift import plan,apply
from complete_moment import plan as paired_plan,paired_power
from spectral_bridge import center
METHODS=['orbit','first','raw','sym','paired','six','zero']
L,R=np.triu_indices(6,1)
def tr3(x,y,z):return ((x@y)*z.swapaxes(-1,-2)).sum(axis=(-2,-1))
def pairings(t):
    if not t:yield ();return
    for j in range(1,len(t)):
        for h in pairings(t[1:j]+t[j+1:]):
            yield ((t[0],t[j]),)+h
SPLITS=tuple(pairings(tuple(range(6))))
def estimate6(E):
    # (6,n,k)
    m=E.shape[1]
    c=E[L].swapaxes(-1,-2)@E[R]/m
    c=.5*(c+c.swapaxes(-1,-2))
    u=dict(zip(zip(L,R),c))
    return np.mean([tr3(u[a],u[b],u[q])for a,b,q in SPLITS])
def brute6(E):
    return np.mean([tr3(E[i].T@E[j],E[k].T@E[l],E[u].T@E[v])for i,j,k,l,u,v in permutations(range(6))])/E.shape[1]**3
@lru_cache(None)
def paired_terms(n):
    a,t=paired_plan((3,),'directed')
    w=[1/prod(range(n-5+j,n+1))for j in range(4)]
    return tuple((z,sum(x*y for x,y in zip(v,w))/a)for z,v in t)
@lru_cache(None)
def plans(n):
    return {name:tuple((z,float(a))for z,a in rule)for name,rule in (
        ('orbit',plan(n,(3,))),('first',plan(n,(3,),'first')),('paired',paired_terms(n)))}
def evaluate(g,G,C):
    # G and C indexed by view. Dimensions (batch,n,n) and (batch,p,p).
    edges=[(a,b,i,j)for a,b,i,j in g if i!=j]
    loops={u:[]for a,b,i,j in g for u in (i,j)}
    for a,b,i,j in g:
        if i==j:loops[i].append(np.diagonal(G[a,b],axis1=1,axis2=2))
    active=sorted({i for a,b,i,j in edges for i in (i,j)})
    c=1.
    for key,items in loops.items():
        if key not in active:c=c*prod(items).sum(-1)
    if not active:return c
    if len(active)==3:
        assert len(edges)==3
        X={}
        for a,b,i,j in edges:X[i,j]=(a,b);X[j,i]=(b,a)
        a,b=X[0,1];u,v=X[1,2];w,t=X[2,0]
        return tr3(C[b,u],C[v,w],C[t,a])
    i,j=active
    cross=[G[a,b]if l==i else G[b,a]for a,b,l,h in edges]
    if len(cross)==1:
        assert loops[i]and loops[j]
        return c*np.einsum('mi,mij,mj->m',prod(loops[i]),cross[0],prod(loops[j]))
    if len(cross)==2:
        v=cross[0]*cross[1]
        if loops[i]:return c*(v.sum(2)*prod(loops[i])).sum(1)
        if loops[j]:return c*(v.sum(1)*prod(loops[j])).sum(1)
        return c*v.sum((1,2))
    return c*np.einsum('mij,mij,mij->m',*cross)
def scores(x,y):
    E=(x,y);n=x.shape[1]
    C={(i,j):u.swapaxes(-1,-2)@v for i,u in enumerate(E)for j,v in enumerate(E)}
    G={(i,j):u@v.swapaxes(-1,-2) for i,u in enumerate(E)for j,v in enumerate(E)if i<=j}
    G[1,0]=G[0,1].swapaxes(-1,-2)
    B=C[0,1]/n;S=.5*(B+B.swapaxes(-1,-2))
    o={'raw':tr3(B,B,B),'sym':tr3(S,S,S)}
    cache={}
    for name,r in plans(n).items():
        q=0.
        for z,a in r:
            if z not in cache:cache[z]=evaluate(z,G,C)
            q=q+a*cache[z]
        o[name]=q
    return o
def checks():
    rng=np.random.default_rng(370)
    for n,k in [(6,2),(7,8),(9,3),(20,4),(40,17),(200,17)]:
        U=center(rng.normal(size=(6,n,k)))
        d=estimate6(U);e=brute6(U)
        assert len(SPLITS)==15 and abs(d-e)<1.e-10
        x=U[:3];y=U[3:]
        r=scores(x,y)
        for label,f in [('orbit',apply),('first',lambda a,b:apply(a,b,rule='first')),
                        ('paired',lambda a,b:paired_power(a,b,(3,)))]:
            v=np.array([f(a,b)for a,b in zip(x,y)])
            err=abs(r[label]-v).max()
            assert err<1.e-8
            yield dict(n=n,k=k,method=label,six=abs(d-e),pair=err)
def person(x,swap):
    x=center(x)/np.sqrt(x.shape[2]);B=len(x)//12
    h=x[:12*B].reshape(2,6,B,*x.shape[1:])
    t=h[int(swap)].swapaxes(0,1);r=h[1-int(swap)].mean(1)
    e=np.mean((t*t).sum(-1))
    ref=estimate6(r)/e**3
    rows=[]
    for sextet in t:
        u=scores(sextet[L],sextet[R])
        v={key:a.mean()/e**3 for key,a in u.items()}
        v['six']=estimate6(sextet)/e**3;v['zero']=0.
        rows.append(v)
    for key in METHODS:
        a=np.array([row[key]for row in rows])
        yield dict(method=key,blocks=B,ref=ref,mean=a.mean(),loss=np.mean((a-ref)**2),
             pooled=(a.mean()-ref)**2,energy=e)
def run():
    d=BASE/'s370out';d.mkdir(exist_ok=True)
    out=ROOT/'results/S370';out.mkdir(exist_ok=True)
    a=pd.DataFrame(checks());a.to_csv(out/'checks.csv',index=False)
    print(a.pair.max(),a.six.max(),flush=True)
    r=[]
    for k in ['things','speed']:
        for name,j,u in dataset(k):
            for view,z in list(u.items())+[('change',u['post']-u['pre'])]:
                for swap in (False,True):
                    r.extend(dict(source=name,person=j,view=view,swap=swap,**q)for q in person(z,swap))
        print(k,'complete',flush=True)
    t=pd.DataFrame(r)
    t.to_csv(d/'moments.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    index=['source','view','swap']
    p=t.pivot(index=index+['person'],columns='method',values='loss')
    for tag in ('zero','six','raw','paired'):
        t['beats_'+tag]=t.loss<t.set_index(index+['person']).index.map(p[tag])
    v=t.groupby(index+['method']).agg(n=('person','size'),mean=('mean','mean'),target=('ref','mean'),
       loss=('loss','mean'),median=('loss','median'),pooled=('pooled','mean'),
       **{k:(k,'sum')for k in t if k.startswith('beats_')}).reset_index()
    v.to_csv(out/'moments.csv',index=False)
    print(v[(v.view=='post')&~v.swap][['source','method','loss','pooled','beats_raw','beats_zero','beats_six']].to_string(index=False))
if __name__=='__main__':run()
