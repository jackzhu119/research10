"""Exact small finite laws and adversarial stopping. S284."""
from collections import Counter
from itertools import product,permutations
from fractions import Fraction as F
from math import prod,log2
from pathlib import Path
import numpy as np,pandas as pd
from assignment_checks import cases
from ordered_groups import (block_group,static,snell,adaptive_snell,online_direct,
                            ray_min,cyclic,product_score,mean,subgroup,act)
from local_orders import categorical

ROOT=Path(__file__).resolve().parents[1]

def likelihood(m,a,c):
    labels=tuple(j for j,u in enumerate(m)for _ in range(u))
    terms={s:prod(w[t]for w,t in zip(a,s))for s in set(permutations(labels))}
    alphabet=tuple(zip(*c))
    assert len(set(alphabet))==len(alphabet) and len(set(map(sum,c)))==1
    f=product_score(terms)
    return f,alphabet,{y:f(y)for y in product(alphabet,repeat=len(a))}

def information(prob,widths,T,U):
    """Independently evaluate I(V_j; Y_<j | V_<j) from histograms."""
    scale=sum(prob.values());t=0
    bags={y:()for y in prob};ratios={y:F(1)for y in prob}
    gap=sum(v/scale*log2(T[y]/U[y])for y,v in prob.items())
    costs=[]
    for b in widths:
        q=Counter();r=Counter();s=Counter();u=Counter();partial={}
        for y,v in prob.items():
            past=y[:t];previous=bags[y];current=tuple(sorted(y[t:t+b]))
            q[past,current]+=v;r[past]+=v;s[previous,current]+=v;u[previous]+=v
            partial[y]=past,previous,current
        cost=0
        for y,v in prob.items():
            a,p,c=partial[y];bags[y]=p+(c,)
            h=F(q[a,c]*u[p],r[a]*s[p,c]);ratios[y]*=h
            cost+=v/scale*log2(h)
        assert cost>=-1e-12
        costs.append(cost);t+=b
    assert abs(gap-sum(costs))<1e-12 and all(T[y]==ratios[y]*U[y] for y in prob)
    return gap,costs

def one(case,m,a,c,b):
    n=len(a);widths=(b,)*(n//b)
    f,alphabet,p=likelihood(m,a,c)
    G=block_group(widths)
    t,orbits=static(G,f,alphabet)
    u=online_direct(p,widths)
    assert set(t)==set(u)
    gap,costs=information(p,widths,t,u)
    ratio={x:t[x]for x in p}
    best=adaptive_snell(widths,p,u)
    assert best==1
    static_on_adaptive=adaptive_snell(widths,p,t)
    unsafe={x:(u[x]if len(x)%b==0 else u[x[:len(x)//b*b]])for x in u}
    within=adaptive_snell(widths,p,unsafe)
    maxdiff=0
    for y in p:
        votes=np.array([[alphabet.index(z)for z in y]])
        observed=categorical(m,np.array([a]),votes,c,b,True)
        for name,values in [('static_finite',t),('adaptive_finite',u)]:
            exact=np.array([float(values[y[:i]])for i in range(n+1)])
            maxdiff=max(maxdiff,np.max(np.abs(np.exp(observed[name][0])-exact)))
    assert maxdiff<1e-11
    assert all(snell(o,t)==snell(o,u)==1 for o in orbits)
    return dict(case=case,n=n,labels=len(m),alphabet=len(alphabet),block=b,paths=len(p),
                   orbits=len(orbits),prefixes=len(t),max_error=maxdiff,static_null_worst=1,
                   adaptive_null_worst=float(best),static_under_feedback=float(static_on_adaptive),
                   holding_between_boundaries=float(within),log_gap_bits=gap,sum_cmi_bits=sum(costs))

def adversarial():
    # Arbitrarily choose second bag after observing the first order.
    a,b=0,1
    p={(a,b,a,a):3,(b,a,a,a):1,(a,b,b,b):1,(b,a,b,b):3}
    u=online_direct(p,(2,2));t=dict(u)
    for x,r in p.items():t[x]=F(r,2)
    cost,_=information(p,(2,2),t,u)
    assert adaptive_snell((2,2),p,u)==1
    worst=adaptive_snell((2,2),p,t);assert worst==F(3,2)
    return [dict(test='static_ratio_under_adaptive_bag_choice',value=str(worst),cmi_bits=cost),
            dict(test='online_ratio_under_adaptive_bag_choice',value='1',cmi_bits=0.)]

def other_groups():
    A=(2,1);B=(1,2);C=(4,2)
    p=Counter({v:4 for v in product((0,1),repeat=3)})
    p[0,0,1]=7;p[0,1,0]=1
    f=product_score(p)
    group=cyclic(3);out=[]
    q,orb=static(group,f,(A,B))
    discrete=ray_min(group,f,(A,),(A,B))
    assert q[A,]==1 and discrete<1
    out.append(dict(example='cyclic_three_discrete',colored=str(discrete),pointwise='',actual_min=str(q[A,])))
    g=((0,1,2,3),(1,0,3,2))
    v=(1,1);w=(2,2);rays=((1,0),(0,1))
    def h(x):return prod(sum(a*b for a,b in zip(z,u))for z,u in zip(x,((1,1),(1,1),(3,1),(1,3))))
    for name,prefix,lo in [('two_equal',(v,v),1),('proportional_but_different',(v,w),F(1,5))]:
        a=ray_min(g,h,prefix,rays);b=ray_min(g,h,prefix,rays,True)
        assert a==lo and b==F(1,5)
        out.append(dict(example=name,colored=str(a),pointwise=str(b),actual_min=str(lo)))
    # Multiple groups with ties. Compare the colored bound to exact
    # finite conditional means, including arbitrary coordinate order.
    both=[]
    for group in (cyclic(4),g,block_group((2,2)),block_group((4,)),((0,1,2,3),(0,2,1,3))):
        v=[A,B,C]
        T,orbits=static(group,h,v)
        bound={p:ray_min(group,h,p,v)for p in T}
        assert all(bound[p]<=T[p]for p in T)
        if group in (block_group((2,2)),block_group((4,))):
            assert T==bound
        assert all(snell(o,bound)==1 for o in orbits)
        both.append(dict(actions=len(group),orbits=len(orbits),prefixes=len(T),
               exact=sum(T[p]==bound[p]for p in T),conservative=sum(T[p]>bound[p]for p in T),
               unsafe=sum(T[p]<bound[p]for p in T)))
    return out,both

def main():
    out=ROOT/'results/S284';out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i,(m,a,c) in enumerate(cases(),1):
        for b in range(1,len(a)+1):
            if len(a)%b==0 and b>1:rows.append(one(i,m,a,c,b))
    q=pd.DataFrame(rows)
    q.to_csv(out/'stopping.csv',index=False)
    pd.DataFrame(adversarial()).to_csv(out/'feedback.csv',index=False)
    a,b=other_groups()
    pd.DataFrame(a).to_csv(out/'ties.csv',index=False)
    pd.DataFrame(b).to_csv(out/'groups.csv',index_label='case')
    print('exact comparisons',len(q),q.paths.sum(),q.orbits.sum(),q.prefixes.sum(),q.max_error.max())
    print('unsafe',sum(q.static_under_feedback>1),sum(q.holding_between_boundaries>1))
    print(q[['static_under_feedback','holding_between_boundaries','log_gap_bits']].max())
if __name__=='__main__':main()
