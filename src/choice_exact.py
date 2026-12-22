"""S237. Exhaustive integer checks independent of matrix-tree enumeration."""
from pathlib import Path
from itertools import product
from collections import defaultdict,Counter
from fractions import Fraction as F
import pandas as pd
from choice_types import raw_law
from thapa_native import ROOT

def encode(y,c,use):
    if not use:return (),y
    out=[];perm=[]
    for i,v in enumerate(y):
        seen=list(dict.fromkeys(reversed(y[:i])))
        if len(seen)>=c-1:
            order=seen+[j for j in range(c)if j not in seen]
            out.append(order.index(v))
            perm.append(order)
    if not out:return y,()
    # independent inverse from a previously observed prefix only
    prefix=y[:-len(out)]
    prev=list(dict.fromkeys(reversed(prefix)))
    prev.extend(j for j in range(c)if j not in prev)
    decoded=list(prefix)
    for i,z in enumerate(out):
        assert prev==perm[i]
        v=prev.pop(z);decoded.append(v);prev.insert(0,v)
    assert tuple(decoded)==y
    return prefix,tuple(out)

def group(c,n,k,r):
    d=defaultdict(list)
    for y in product(range(c),repeat=n):
        pr,x=encode(y,c,r)
        grams=Counter(x[i:i+k+1] for i in range(len(x)-k))
        d[(pr,x[:k],tuple(sorted(grams.items())))].append((x,y))
    return d

def integral(poly):
    return sum((x/F(i+1))for i,x in enumerate(poly))
def update(poly,delta):
    out=poly+[F(0)]
    for j,p in enumerate(poly):out[j+1]+=p*delta
    return out
def verify(c,n,k,r):
    d=group(c,n,k,r)
    count=bad=opps=forced=0
    for (pr,_,_),g in d.items():
        ct=Counter(x[:j] for x,y in g for j in range(k,len(x)+1))
        totals=F(0)
        for x,y in g:
            poly=[F(1)]
            for j,(v,w,_,raw)in enumerate(raw_law(x,c,k),k):
                count+=1
                assert v==[ct[x[:j]+(h,)]for h in range(c)]
                assert w==ct[x[:j]]
                # Payoff depends on strictly earlier symbols (including
                # information beyond k), current position and past scores.
                guess=(j+sum((i+1)*t for i,t in enumerate(x[:j])))%c
                delta=F(int(guess==x[j]))-F(v[guess],w)
                poly=update(poly,delta)
                bad+=any(a*sum(raw)!=b*w for a,b in zip(v,raw))
                opps+=sum(t>0 for t in v)>1
                forced+=int(sum(t>0 for t in v)==1 and sum(t>0 for t in raw)>1)
            totals+=integral(poly)
        if totals!=len(g):raise AssertionError
    return dict(alphabet=c,length=n,order=k,rank=r,paths=c**n,types=len(d),prefixes=count,opportunities=opps,
                wrong_proportion=bad,forced_vs_raw=forced,exact_mean_one=len(d))
def frozen():
    # Balanced pairs. No current information whatsoever. A score can recall
    # the previous choice. The second is forced; a fixed-score randomization
    # fails because the counterfactual score must change with the first label.
    n=5;data=list(product([0,1],repeat=n));wrong=0;valid=0
    for x in data:
        predicted=tuple(1-q for q in x)
        hits=[sum(p==1-y for p,y in zip(predicted,seq)) for seq in data]
        p=F(hits.count(n),len(data))
        conditional=F(sum(all(1-q==1-y for q,y in zip(seq,seq)) for seq in data),len(data))
        assert p==F(1,32) and conditional==1
        wrong+=p<=F(1,20);valid+=conditional<=F(1,20)
    return dict(pairs=n,paths=len(data),frozen_p=float(p),frozen_false_rejections=wrong,
                replay_p=float(conditional),replay_false_rejections=valid,conditional_e=1)
def main():
    out=ROOT/'results/S237';out.mkdir(exist_ok=True)
    a=pd.DataFrame([verify(c,n,k,r)for c,h in [(2,10),(3,7)] for n in range(1,h+1)
                   for r in [False,True]for k in [0,1,2]])
    b=pd.DataFrame([frozen()])
    a.to_csv(out/'enumeration.csv',index=False);b.to_csv(out/'carryover.csv',index=False)
    print(a.sum().iloc[4:].to_string());print(b.to_string(index=False))
if __name__=='__main__':main()
