"""Independent integer queue witness for S126, including multiplicities."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys,csv
import numpy as np
from equal_packets import rotation,affected,PairClock
from marginal_reference import Marginal

def queue(lengths,assignment,L):
    ix=0
    bank=[[],[]]
    for n,c in zip(lengths,assignment,strict=True):
        bank[c].extend(range(ix,ix+n));ix+=n
    a,b=[u[-L:] for u in bank]
    out=[0]*ix
    for z,other in [(a,b),(b,a)]:
        for j in (z if len(z)==L else z[:-1]):out[j]=len(other)
    return tuple(out),2*len(a)*len(b)

def cases(lengths,n,L):
    rows=Counter()
    keep=affected(lengths,n,L)
    for mask in product(range(2),repeat=len(lengths)):
        y=[i for k in mask for i in (k,1-k)]
        a=[v for m in lengths for v in (m,m)]
        r=queue(a+[n],y+[0],L)
        assert r==rotation(lengths,n,L,mask),(lengths,n,L,mask)
        rows[r]+=1
    assert len(rows)==2**len(keep) and set(rows.values())=={2**(len(lengths)-len(keep))}
    assert n or len(rows)==1
    return len(keep),len(rows),sum(rows.values())

def symbolic():
    import sympy as sp
    u,v,x,y,s,t=sp.symbols('u v x y s t',real=True)
    forward=u*x+v*y;reverse=u*y+v*x
    avg=(u+v)*(x+y)/2
    assert sp.simplify((forward+reverse)/2-avg)==0
    assert sp.simplify((forward-reverse)**2/4-((u-v)*(x-y)/2)**2)==0
    # Same random orientation acts jointly on the first and second powers.
    f=u*s+v*t;r=u*t+v*s
    assert sp.simplify((forward*f+reverse*r)/2-avg*(u+v)*(s+t)/2-
                       (u-v)**2*(x-y)*(s-t)/4)==0
    a,b=sp.symbols('a b',positive=True)
    mu,nu=sp.symbols('mu nu',real=True)
    union=(a*mu+b*nu)/(a+b)
    assert sp.simplify((mu+nu)/2-union-(b-a)*(mu-nu)/(2*(a+b)))==0
    return sp.__version__

def compare(L,seed):
    rng=np.random.default_rng(seed);start=np.array([[.67,.5],[0.,1.]])
    pm=PairClock(L,start);g=Marginal(2,L,start)
    count=0;res=0.
    for n in rng.integers(1,max(3,min(L+5,152)),size=100):
        for _ in range(2):
            z=rng.normal(size=(n,2));pm.consume(z);g.consume(z)
            res=max(res,np.max(abs(pm.moments()-g.moments())))
            count+=1
    assert res<1.e-11
    return count,res

def run(dest):
    version=symbolic()
    audit=[]
    for L in range(2,13):
        for q in range(1,5):
            summary=Counter()
            for lengths in product(range(1,5),repeat=q):
                for n in range(7):
                    r,unique,allrows=cases(lengths,n,L)
                    group='closed' if not n else ('mature' if sum(lengths)>=L else 'filling')
                    summary[group,r,'scenarios']+=1
                    summary[group,r,'rows']+=allrows
                    summary[group,r,'distinct']+=unique
            for g,r in sorted({(g,r) for g,r,k in summary}):
                audit.append(dict(L=L,pairs=q,group=g,bits=r,
                    **{s:summary[g,r,s] for s in ['scenarios','rows','distinct']}))
    const=[]
    for m in range(1,152):
        h=(750+m-1)//m
        keep=affected([m]*h,m,750)
        assert len(keep)==1+int(750%m>0)
        for t in range(h):
            lo=max(750-m,0);hi=750
            assert (h-t-1 in keep)==bool(set(range(t*m,(t+1)*m)).intersection(range(lo,hi)))
        const.append(dict(length=m,pairs=h,bits=len(keep),oldest_age_pair=h-min(keep),youngest_age_pair=h-max(keep)))
    # Swapping the unequal second pair changes the completed state.
    ex=[3,3,2,4]
    a=queue(ex,[0,1,0,1],10);b=queue(ex,[0,1,1,0],10)
    assert a[0]!=b[0] and a[1]==b[1]
    # A full-bank example with unequal lengths, both signs full in both schedules.
    full=[5,5,2,4]
    c=queue(full,[0,1,0,1],5);d=queue(full,[0,1,1,0],5)
    assert c[0]!=d[0] and c[1]==d[1]
    check=[dict(L=L,seed=i,events=n,max_gap=err,sympy=version) for i,L in enumerate([2,3,4,11,38,47,149,233,750],126)
           for n,err in [compare(L,i)]]
    dest.mkdir(parents=True,exist_ok=True)
    for k,v in [('exhaustive',audit),('fixed',const),('observer',check)]:
        with (dest/(k+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=v[0].keys(),lineterminator='\n')
            writer.writeheader();writer.writerows(v)
    print('scenarios',sum(r['scenarios'] for r in audit),'rows',sum(r['rows'] for r in audit),
          'one_bit',sum(r['bits']==1 for r in const),'stream_error',max(r['max_gap'] for r in check))
if __name__=='__main__':run(Path(sys.argv[1]))
