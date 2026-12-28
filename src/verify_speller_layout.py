"""S587. Check pair and gap claims with independent enumeration."""
from itertools import combinations
import numpy as np
import pandas as pd
from speller_layout import one,base,metrics,verify,commands
from openbmi_table import codebook,tab,BASE


def check(arr,h):
    a=np.array(arr)
    k=len(a)//(2*h)
    sets=[frozenset(np.flatnonzero(x))for x in a.T]
    z=[len(i.symmetric_difference(j))for i,j in combinations(sets,2)]
    d=[j-i for p in sets for i,j in combinations(sorted(p),2)]
    m=metrics(a,h)
    assert min(z)==m['min_distance']and len(set(sets))==m['distinct']
    assert min(d)==m['min_gap']
    assert sum(len(i&j)for i,j in combinations(sets,2))==len(a)*h*(h-1)//2
    assert all(len(x)==2*k for x in sets)
    # Perfect-score ties and all one-bit perturbations (counts, not simulated physiology).
    def acc(y,q):
        s=q@a
        mx=s.max(1)
        diff=s-mx[:,None]
        return (diff[np.arange(len(s)),y]==0)/np.sum(diff==0,axis=1)
    y=np.arange(h*h)
    perfect=acc(y,a.T)
    scores=[]
    for i in range(len(a)):
        x=a.T.copy();x[:,i]=1-x[:,i]
        scores.extend(acc(y,x))
    assert abs(perfect.mean()-m['distinct']/(h*h))<=1.e-13
    assert min(scores)>=0 and max(scores)<=1
    return dict(**m,perfect_uniform=perfect.mean(),one_bit=np.mean(scores),one_bit_cases=len(scores),
        failed_single_bit=int(np.sum(np.array(scores)!=1)),guaranteed_radius=int((min(z)-1)//2))


def neutral(b):
    m,n=b.shape
    # Every fixed target under all cyclic column rotations.
    # For a complete binary panel AUC = [sum of positive midranks - a(a+1)/2]/a(m-a).
    from scipy.stats import rankdata
    v=np.random.default_rng([587,m])
    probes=np.vstack([np.eye(m),np.arange(m),np.zeros(m),v.integers(0,7,(70,m))])
    r=rankdata(probes,axis=1)
    a=b[:,0].sum()
    auc=(r@b-a*(a+1)/2)/(a*(m-a))
    err=np.max(abs(auc.mean(1)-.5))
    assert err<2.e-13 and (b.sum(1)==6).all()
    return dict(probes=len(probes),max_auc_error=err)


def run():
    for h in range(2,49):
        x=one(h);m=metrics(x,h)
        assert m['distinct']==h*h and m['min_gap']==(h+1)//2
        assert m['min_distance']==2
    b=base();verify(b)
    for g in commands(32,587):assert verify(g)==verify(b)
    r=[]
    for name,x in [('recorded',codebook()),('proposed',b)]:
        for j in range(1,6):
            g=x[:12*j]
            r.append(dict(layout=name,**check(g,6),**neutral(g)))
    tab(587,'geometry',r)
    tab(587,'witness',[dict(sequence=1+i//12,slot=1+i%12,**{'item_'+str(j):int(u)+1
                for j,u in enumerate(np.flatnonzero(q),1)})for i,q in enumerate(b)])
    print(pd.DataFrame(r)[['layout','sequences','distinct','min_gap','max_shared','min_distance',
          'perfect_uniform','one_bit']].to_string(index=False))


if __name__=='__main__':run()
