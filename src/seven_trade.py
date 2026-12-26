"""S372. Search all three-pair switches on a 4:3 block, exact fractions.

In a group of seven positions containing three ones, choose three
disjoint pairs. On paths with one 1 per pair, change the uniform
mass by the product of the three ordered bit differences divided by 70.
There are eight affected paths, four of each sign. For events concerning
any two positions one pair is untouched, so switching that pair cancels
the two signed changes. This is the elementary strength-two design trade.
Only the prospective information criterion is specific here.
"""
from itertools import combinations
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import prod,comb
import pandas as pd
from measure_source import ROOT

def words(n,k):
    return tuple(tuple(int(j in s)for j in range(n))for s in combinations(range(n),k))
def trades(pos):
    if not pos:yield ();return
    for a,b in enumerate(pos[1:],1):
        for sub in trades(pos[1:a]+pos[a+1:]):
            yield ((pos[0],b),)+sub
def multiplier(x,pairs,sgn):return 2+sgn*prod(x[i]-x[j]for i,j in pairs)
def margins(w,u):
    out=Counter()
    for x,q in zip(w,u):
        for a,b in combinations(range(len(x)),2):out[a,b,x[a],x[b]]+=q
    return out
def summary(w,u):
    total=sum(u)
    assert all(z>=0 for z in u)
    g=F(0);s=F(0);r=F(0);h=F(0)
    for t in range(len(w[0])):
        prefix=defaultdict(lambda:[0]*4)
        for x,a in zip(w,u):
            prefix[x[:t]][2*x[t]+(x[t+1]if t+1<len(x)else 0)]+=a
        for q in prefix.values():
            a,b=sum(q[:2]),sum(q[2:])
            if a+b:
                g+=max(a,b);s+=F(4*a*b,a+b)
            if min(q)>0:
                r+=16/sum(F(1,y)for y in q)
                h+=sum(q)
    return dict(info=r/total,guess=g/total,gini=s/total,full=h/total)
def scan():
    w=words(7,3);u=[2]*len(w);m=margins(w,u);base=summary(w,u)
    for i in range(7):
        for b in trades(tuple(j for j in range(7)if j!=i)):
            for sign in (-1,1):
                v=[multiplier(x,b,sign)for x in w]
                assert Counter(v)=={1:4,2:27,3:4}and margins(w,v)==m
                a=summary(w,v);diff={k:a[k]-base[k]for k in a}
                assert diff['gini']<0
                yield dict(pairs='-'.join(str(l+1)+str(r+1)for l,r in b),sign=sign,**diff)
def run():
    out=ROOT/'results/S372';out.mkdir(exist_ok=True)
    a=list(scan());assert len(a)==210
    print('base',summary(words(7,3),[2]*35))
    for label,p in [('information',lambda x:x['info']>0),
           ('and guess',lambda x:x['info']>0 and x['guess']<=0),
           ('also full',lambda x:x['info']>0 and x['guess']<=0 and x['full']>=0)]:
        r=[x for x in a if p(x)]
        print(label,len(r))
        if r:print('highest',max(r,key=lambda x:x['info']))
    pd.DataFrame(a).to_csv(out/'trades.csv',index=False)
if __name__=='__main__':run()
