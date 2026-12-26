"""S354. Compare last-exit counting to literal paths, support and deletion checks."""
from cycle_entropy import (trails,law,uniform,trees,count,display_counts,
      metrics,partitions,circulant,valid)
from collections import Counter
from itertools import product
from measure_source import ROOT
from math import factorial,prod,log2
import pandas as pd
import numpy as np
from functools import lru_cache

def brute(a,start=0):
    def grow(x):
        if len(x)==n+1:
            yield tuple(x)
            return
        i=x[-1]
        for j in range(m):
            if a[i,j]:
                a[i,j]-=1
                yield from grow(x+[j])
                a[i,j]+=1
    n=a.sum();m=len(a)
    yield from grow([start])

def small():
    g=np.random.default_rng(10)
    for m,n in [(2,7),(3,8),(4,9)]:
        for i in range(100):
            x=g.integers(m,size=n+1)
            if i%2:x[-1]=x[0]
            a=np.zeros((m,m),int);np.add.at(a,(x[:-1],x[1:]),1)
            c=list(brute(a,x[0]))
            t=trails(a,x[0],x[-1])
            assert t==len(c)
            assert law(a,x[0],x[-1])==np.bincount([p[1]for p in c],minlength=m).tolist()
            yield dict(m=m,n=n,case=i,closed=x[0]==x[-1],paths=t)

def samples():
    for f,a in enumerate([circulant(3,[1,1]),circulant(3,[2,1]),
           np.array([[1,2,0],[1,0,2],[1,1,0]]),display_counts(circulant(2,[1]),2)]):
        p=set(brute(a));t=trails(a,0,0);assert t==len(p)
        z=Counter(tuple(uniform(a,0,seed=i+f*30000))for i in range(20000))
        assert z.keys()==p
        # For each literal path verify the finite probability formula.
        # Conditional on a tree sampled proportional to the product of
        # its multiplicities, independently permute the other edges.
        mass=0.;err=0.
        for path in p:
            row=a.copy();u=1.
            for i in range(1,len(a)):
                j=path[1+max(h for h,k in enumerate(path[:-1])if k==i)]
                u*=a[i,j];row[i,j]-=1
            u/=trees(a)
            for r in row:u*=prod(factorial(int(b))for b in r)/factorial(int(sum(r)))
            err=max(err,abs(u*t-1.));mass+=u
        assert err<1.e-11 and abs(mass-1)<1.e-10
        yield dict(case=f,m=len(a),windows=a.sum(),paths=len(p),trials=sum(z.values()),
               error=err,empirical_tv=.5*sum(abs(z[k]/sum(z.values())-1/t)for k in p))

def graphs(m,r):
    t=[a for a in product(range(r+1),repeat=m-1)if sum(a)==r]
    a=np.zeros((m,m),int)
    def extend(j,b):
        if j==m:
            if not b.any()and trees(a)>0:yield a.copy()
            return
        for row in t:
            u=np.array(row[:j]+(0,)+row[j:])
            if np.any(u>b):continue
            a[j]=u
            yield from extend(j+1,b-u)
    yield from extend(0,np.full(m,r))

def network():
    for m,maximum in [(2,6),(3,14),(4,6),(5,3)]:
        for r in range(1,maximum+1):
            s=4;e=.25
            candidates=[metrics(circulant(m,p),s,e)for p in partitions(r,m-1)]
            log=[]
            for a in graphs(m,r):
                u=metrics(a,s,e)
                if len(log)<6:
                    v=display_counts(a,s)
                    assert count(a,s)==trails(v,0,0)
                    y=uniform(v,seed=r+m+len(log))
                    b=np.zeros_like(v);np.add.at(b,(y[:-1],y[1:]),1)
                    np.testing.assert_array_equal(v,b)
                u["peak"]=a.max()/r
                log.append(u)
            t=pd.DataFrame(log);c=pd.DataFrame(candidates)
            for k in ['informative','entropy_macro','probability']:
                assert abs(t[k].max()-c[k].max())<1.e-10
            assert abs(t.phase_guess.min()-c.phase_guess.min())<1.e-10
            for cap in range(1,r+1):
                z=c[c.phase_guess<=cap/r+1.e-10]
                if not len(z):continue
                allowed=t[t.peak<=cap/r+1.e-10]
                assert abs(z.informative.max()-allowed.informative.max())<1.e-10
            if m<=3:
                assert abs(t.loc[t.entropy_macro.idxmax(),'path_bits']-t.path_bits.max())<1.e-10
            yield dict(m=m,r=r,s=s,matrices=len(log),profiles=len(c),entropy=t.entropy_macro.max(),
               path_max=t.path_bits.max(),circulant_max=c.path_bits.max(),phase_guess=t.phase_guess.min(),
               max_informative=t.informative.max(),max_prob=t.probability.max())

def deletion():
    for m,parts,s in [(2,[1],2),(2,[2],2),(3,[1],2),(3,[1,1],1),(3,[3,2],1)]:
        a=circulant(m,parts)
        groups=a[a>0]
        b=int(groups.sum())*s*s
        mask=((np.arange(1<<b)[:,None]>>np.arange(b))&1)
        v=np.zeros(len(mask),bool);informative=np.zeros(len(mask),int);start=0
        for n in groups:
            t=mask[:,start:start+n*s*s].reshape(len(mask),s*s,n).sum(2)
            good=t.min(axis=1)>0
            informative+=good*t.sum(1);v|=good;start+=n*s*s
        r=mask.sum(1)
        for e in [.1,.25,.5,.8]:
            f=metrics(a,s,e);p=e**(b-r)*(1-e)**r
            err=max(abs(v@p-f['probability']),abs(informative@p/(b*(1-e))-f['informative']))
            assert err<1.e-10
            yield dict(m=m,s=s,r=sum(parts),design='-'.join(map(str,parts)),e=e,
                       masks=len(mask),error=err)
def run():
    out=ROOT/'results/S354';out.mkdir(exist_ok=True)
    for tag,source in [('trails',small()),('sampler',samples()),('networks',network()),('erasures',deletion())]:
        t=pd.DataFrame(source);t.to_csv(out/f'{tag}.csv',index=False)
        print(tag,len(t))
        if tag=='networks':print(t.matrices.sum(),'best minus profile',float((t.path_max-t.circulant_max).max()))
        if tag=='sampler':print(t.to_string(index=False))
        if tag=='erasures':print('max',t.error.max())
    a=pd.DataFrame(dict(weights='-'.join(map(str,p)),e=e,**metrics(circulant(m,p),4,e))
        for m,r in [(2,10),(3,5),(4,5),(5,8)]for p in partitions(r,m-1)for e in [.1,.2,.25,.4])
    a.to_csv(out/'profiles.csv',index=False)
    print(a[(a.m==3)&(a.e==.25)].round(5).to_string(index=False))
if __name__=='__main__':run()
