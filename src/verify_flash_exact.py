"""S589: brute force checks, including asymmetric masks and repeated edges."""
import numpy as np
from itertools import permutations,combinations
from math import factorial
from flash_exact import graph,pattern,count,probabilities,estimate,row_column


def check(m,nt,seed):
    r=np.random.default_rng(seed)
    perms=np.array(list(permutations(range(m-2))))
    for _ in range(nt):
        n=r.integers(3,2*m+1)
        a=np.zeros((m,n),int)
        for i in range(n):a[r.choice(m,2,replace=False),i]=1
        a[:,1]=a[:,0]
        s=r.normal(size=m)
        key=pattern(s[:2],s[2:])
        g,e=graph(a)
        actual=probabilities(g,e,key)
        for i,edge in enumerate(e):
            total=0
            for v in (edge,edge[::-1]):
                z=np.zeros((len(perms),m))
                z[:,list(v)]=sorted(s[:2],reverse=True)
                z[:,a[:,i]==0]=np.sort(s[2:])[::-1][perms]
                hits=(z@a<=s[:2].sum()+1.e-10).all(1).sum()
                assert count(g,v,key)==hits
                total+=int(hits)
            den=2*len(perms)*e.count(edge)
            y,loss=actual[i]
            assert y*den==total and loss==(e.count(edge)-1)*y
    return nt*factorial(m-2)*2


def test():
    n=sum(check(m,20,589+m)for m in range(4,9))
    r=np.random.default_rng(589)
    for h in range(2,9):
        p=np.eye(h,dtype=int)
        a=np.vstack([np.repeat(p,h,1),np.tile(p,h)])
        for _ in range(60):
            s=r.normal(size=2*h)
            acc,miss=estimate(a,s[:2],s[2:])
            assert acc==row_column(s[0],s[1],s[2:])and miss==0
    try:pattern([1,2],[2,1])
    except ValueError:pass
    else:raise AssertionError('unexpected distinct-pair tie')
    print('100 multigraphs',n,'per-root permutations, 420 independent square checks')


if __name__=='__main__':test()
