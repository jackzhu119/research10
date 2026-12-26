"""S343. Exhaust all untouched backgrounds, signed interventions, and supports."""
from itertools import product
import numpy as np
import pandas as pd
from measure_source import ROOT
from shared_exposure import Menu,full
from slice_effect import score

def expand(inventory):
    x=tuple(inventory)
    if not sum(x):yield ();return
    for j,m in enumerate(x):
        if m:
            counts=list(x);counts[j]-=1
            for w in expand(counts):yield (j,)+w
def assignments(m):
    return np.array(list(expand(m)),int)

def outcome(x):
    y=np.zeros(len(x))
    for j in range(x.shape[1]):
        t=x[:,j]+1
        y+=np.sin(t*(j+1)+.2*y)+.17*t*y
    return y

def test(menu):
    n=menu.n;m=menu.totals;k=menu.k;d=menu.reserve
    u=assignments(m)
    tails=assignments(tuple(a-b for a,b in zip(m,d)))
    signs={w:(-1)**sum(w)for w in menu.words}
    for L in range(k,n+1):
        S=list(range(L-k,L))
        # Independently find exact common support by projection of the
        # full sample onto all visible cells. No capacity formula used.
        support={w:set()for w in menu.words}
        for row in u:
            w=tuple(row[S])
            if w in support:support[w].add(tuple(row[:L-k]))
        common=set.intersection(*support.values())
        ok=bool(common)
        yes=n-L>=menu.need
        assert ok==yes
        rec=dict(inventory='-'.join(map(str,m)),k=k,arms=len(menu.words),reserve='-'.join(map(str,d)),
            n=n,L=L,need=menu.need,available=n-L,orders=len(u),supported=ok,overlap=len(common))
        if not ok:
            try:menu.score(u,S,L,signs)
            except ValueError:pass
            else:raise AssertionError('missing positivity error')
            yield rec;continue
        assert common==set(map(tuple,tails[:,:L-k]))
        # Each arm uses exactly the same background law.
        truth=0.;control=0.
        for w,a in signs.items():
            X=np.c_[tails[:,:L-k],np.broadcast_to(w,(len(tails),k))]
            truth+=a*outcome(X).mean()
            control+=a*np.sin(X.sum(1)).mean()
        omega=menu.score(u,S,L,signs)
        y=outcome(u[:,:L]);pred=np.sin(u[:,:L].sum(1))
        main=omega@y/len(u);aug=omega@(y-pred)/len(u)+control
        # Single rule completing observed words at fixed hidden positions.
        single=np.zeros(len(u))
        for w,b in signs.items():
            supplement=sum(([j]*(d[j]-w.count(j))for j in range(len(d))),[])
            q=(u[:,S]==w).all(1)&(u[:,L:L+menu.need]==supplement).all(1)
            single[q]=b/np.mean(q)
        direct=single@y/len(u)
        err=max(abs(truth-x)for x in [direct,main,aug])
        assert err<1.e-9
        regret=np.mean((y*single)**2)-np.mean((y*omega)**2)
        assert regret>=-1.e-7
        # Conventional arm means use different remaining inventories.
        naive=sum(b*y[(u[:,S]==w).all(1)].mean()for w,b in signs.items())
        yield dict(**rec,truth=truth,estimate=main,naive=naive,naive_gap=naive-truth,
                   error=err,variance_saved=regret)

def run():
    menus=[]
    for m in [(2,2),(3,2),(3,3),(5,3),(2,2,2),(3,3,2),(3,2,2),(3,1,2),(2,2,2,2)]:
        menus.append(full(m,1))
        if min(m)>=2:menus.append(full(m,2))
        if min(m)>=3:menus.append(full(m,3))
        if len(m)>=3:
            menus.append(Menu.create(m,[(0,1),(1,2),(2,0)]))
            menus.append(Menu.create(m,[(0,0),(0,1),(2,0)]))
    t=pd.DataFrame(v for M in menus for v in test(M))
    out=ROOT/'results/S343';out.mkdir(exist_ok=True)
    t.to_csv(out/'supports.csv',index=False)
    print('menus',len(menus),len(t),'visible sets',t.supported.sum(),'supported',
      'error',t.error.max(),'naive median absolute gap',t.naive_gap.abs().median())
    eq=[]
    for n in range(2,10):
        for m in range(1,n):
            x=assignments((n-m,m))
            for L in range(1,n):
                for k in range(1,min(n-m,m,L,n-L)+1):
                    M=full((n-m,m),k);S=list(range(k))
                    a=M.score(x,S,L,{w:(-1)**(k-sum(w))for w in M.words})
                    e=np.max(abs(a-score(x,S,L)))
                    assert e<1.e-10
                    eq.append(dict(n=n,m=m,visible=L,k=k,error=e))
    u=pd.DataFrame(eq);u.to_csv(out/'binary.csv',index=False)
    print(len(u),'binary comparisons',u.error.max())
    # Example: exposure makes hidden partners relevant.
    x=assignments((3,3,2));S=[0];M=full((3,3,2),1)
    w=M.score(x,S,3,{(0,):-1,(1,):1})
    e=w@(x[:,3]==1)/len(w)
    assert abs(e)>.01
    print('future label violation',e)
if __name__=='__main__':run()
