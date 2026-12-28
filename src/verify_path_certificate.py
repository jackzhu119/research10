"""Compare both witnesses to literal enumeration of all two-by-three paths."""
from itertools import permutations
import numpy as np
from certified_order import certificate
from path_certificate import bound


def brute(n=1000):
    rng=np.random.default_rng(572)
    paths=np.array([r for r in permutations(range(6))if r[0]<r[3]])
    first=paths[:,[0,1,3,4]]
    second=paths[:,[1,2,4,5]]
    rows=[]
    for family in ['interval','sparse','ties','collision']:
        stats=dict(family=family,graphs=n,unique=0,global_bound=0,distinct_bound=0,wrong=0)
        for q in range(n):
            if family in ['interval','collision']:
                t=np.cumsum(rng.integers(1,7,size=(2,3)),axis=1).ravel()+np.repeat([0,1000],3)
                a=t[None,:]-t[:,None]
                a[(a>12)|(a<0)]=0
                if family=='collision':a[(a==0)&(rng.random((6,6))<.4)]=15
            else:
                a=rng.integers(0,50 if family=='sparse'else 4,size=(6,6))
                a[rng.random((6,6))<.25]=0
            np.fill_diagonal(a,0)
            order=rng.permutation(6);a=a[order][:,order]
            e=np.column_stack((*a.nonzero(),a[a>0]))
            e=e[rng.permutation(len(e))]
            val=a[first,second]
            cost=np.where((val>0).all(1),val.sum(1),np.inf)
            ok=np.isfinite(cost).any() and np.sum(cost==cost.min())==1
            stats['unique']+=int(ok)
            for fn,k in [(certificate,'global_bound'),(bound,'distinct_bound')]:
                out=fn(6,e,2,3)
                if out['status']!='certified':continue
                stats[k]+=1
                assert ok and out['cost']==cost.min()
                assert np.array_equal(np.lexsort((out['time'],out['group'])),paths[cost.argmin()])
        rows.append(stats)
    return rows


if __name__=='__main__':
    from first_order import tab
    rows=brute()
    tab(572,'synthetic',rows)
    print(rows)
