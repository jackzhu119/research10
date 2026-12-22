"""S275 exact arithmetic check, independent of the count recursion."""
from fractions import Fraction as F
from itertools import permutations,product
from collections import defaultdict
from math import prod
from pathlib import Path
import numpy as np,pandas as pd
from assignment_evidence import categorical
ROOT=Path(__file__).resolve().parents[1]
def cases():
    for mult,target,w in [((1,1),(0,1),((9,1),(1,9))),
                           ((2,2),(0,1,1,0),((8,2),(3,7))),
                           ((3,3),(1,0,0,1,1,0),((6,4),(1,9))),
                           ((1,1,1),(0,2,1),((7,1,2),(2,5,3),(1,2,7))),
                           ((2,1,1),(1,2,0,0),((8,1,1),(2,7,1),(1,4,5))),
                           ((2,1),(0,1,0),((1,3,6),(8,1,1))),
                           ((2,2),(0,1,1,0),((1,2),(1,2)))]:
        a=tuple(tuple(5 if j==k else 1 for j in range(len(mult)))for k in target)
        yield mult,a,w

def allprefix(paths):
    """Ordered so children have already been processed."""
    return sorted({s[:t]for s in paths for t in range(len(s)+1)},key=lambda s:(-len(s),s))

def exact(m,a,w):
    n=sum(m);k=len(w[0])
    y=list(product(range(k),repeat=n))
    hidden=sorted(set(permutations(tuple(i for i,f in enumerate(m)for _ in range(f)))))
    weights=[prod(a[i][v]for i,v in enumerate(c))for c in hidden]
    raw={}
    for s in allprefix(y):
        like=[prod(w[c[j]][u]for j,u in enumerate(s))for c in hidden]
        raw[s]=F(len(hidden)*sum(u*v for u,v in zip(weights,like)),sum(weights)*sum(like))
    orbits=defaultdict(list)
    for s in y:orbits[tuple(sorted(s))].append(s)
    safe={};minimum={};bags=[]
    for c,paths in orbits.items():
        pay=defaultdict(list)
        for s in paths:
            for t in range(n+1):pay[s[:t]].append(raw[s])
        assert sum(pay[()])==len(paths)
        for z,v in pay.items():
            cond=sum(v)/len(v)
            if z not in safe or cond<safe[z]:
                safe[z]=cond;minimum[z]=(c,len(v),len(paths))
        bags.append((c,paths,pay))
    # Stop on the one minimizing prefix, otherwise at n.
    for z,(c,num,den)in minimum.items():
        prob=F(num,den)
        bumped=(1-prob*safe[z])+prob*(safe[z]+F(1,100))
        assert bumped==1+prob/100 and bumped>1
    def optimal(pay,u):
        # Weighted sums of attainable payoffs over leaves. Continue to
        # individually optimal children or stop the whole subtree now.
        d={}
        for z in sorted(pay,key=len,reverse=True):
            continuation=sum(d.get(z+(j,),0)for j in range(k))
            d[z]=max(len(pay[z])*u[z],continuation)
        return d[()]/len(pay[()])
    def crossing(paths,u):
        mx=sorted((max(u[s[:t]]for t in range(n+1))for s in paths),reverse=True)
        return max(F(i+1,len(mx))*v for i,v in enumerate(mx))
    rows=[]
    for c,paths,pay in bags:
        assert optimal(pay,safe)==1
        assert crossing(paths,safe)==1
        z=optimal(pay,raw)
        g=crossing(paths,raw)
        fixed=[sum(raw[s[:t]]for s in paths)/len(paths)for t in range(n+1)]
        rows.append(dict(bag=''.join(map(str,c)),size=len(paths),endpoint=1,stopping=1,crossing=1,
           naive_stop=float(z),naive_fraction=str(z),naive_cross=float(g),
           naive_fixed=float(max(fixed)),worst_fixed_time=fixed.index(max(fixed))))
    return y,raw,safe,pd.DataFrame(rows)
def run():
    d=ROOT/'results/S275';d.mkdir(exist_ok=True)
    items=[];audit=[]
    for i,(m,a,w)in enumerate(cases()):
        y,r,s,t=exact(m,a,w)
        z=categorical(m,np.repeat([a],len(y),axis=0),np.array(y),w)
        worst=0.
        for name,p in [('finite',s),('naive',r)]:
            u=np.array([[float(p[v[:j]])for j in range(len(v)+1)]for v in y])
            worst=max(worst,np.max(np.abs(np.exp(z[name])-u)))
        assert worst<1.e-11
        # A deterministic, aligned vote ordering shows why arbitrary within-pass drift is outside H0.
        roof=max(s[x]for x in y)
        audit.append(dict(case=i+1,quota=str(m),observations=len(w[0]),orders=len(y),
           bags=len(t),prefixes=len(s),num_comparisons=sum(len(x)+1 for x in y),max_error=worst,
           max_safe_stopping=t.stopping.max(),max_naive_stopping=t.naive_stop.max(),max_naive_fixed=t.naive_fixed.max(),
           bags_breaking_naive=(t.naive_stop>1).sum(),point_mass_max=float(roof)))
        items.append(t.assign(case=i+1))
    h=pd.DataFrame(audit)
    h.to_csv(d/'checks.csv',index=False)
    q=pd.concat(items);q.to_csv(d/'orbits.csv',index=False)
    # Constant observed letters, but misrepresented by two position-specific
    # channels. Reversing just the second channel destroys exchangeability
    # of score vectors even under an exchangeable letter stream.
    from assignment_evidence import monitor
    x=np.array([[[.9,.1],[.1,.9]],[[.9,.1],[.9,.1]]])
    w=np.array([[[5.,1.],[1.,5.]]]*2)
    end=np.exp(monitor((1,1),w,x)['wide'][:,-1])
    bad=F(2*(25*81+1),26*82)
    np.testing.assert_allclose(end,[float(bad),1.])
    assert bad>1
    pd.DataFrame(dict(letters=['AA','AA'],encoding=['slot-dependent','constant'],terminal=end,
                      exact=[str(bad),'1'])).to_csv(d/'counterexample.csv',index=False)
    print(h.to_string(index=False))
    print(q.nlargest(4,'naive_stop').to_string(index=False))
if __name__=='__main__':run()
