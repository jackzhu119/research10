"""Strengthen the global path bound by distinct tails or distinct heads."""
import numpy as np
from certified_order import certificate


def bound(n,edges,count,length=None,width=None):
    """Require an attained and strict lower bound from at least one side.

    A path cover uses n-count distinct tails. At any given tail the actual
    chosen edge costs at least the minimum outgoing lag. Equality in this
    sum requires using exactly the cheapest tails and their cheapest links
    if both decisions are strict. The incoming argument is identical.
    """
    # Run the original checks, including input validation. The original
    # cover result is returned separately by callers even on abstention.
    e=np.asarray(edges)
    initial=certificate(n,e,count,length,width)
    k=n-count
    if len(e)<k or k==0:return initial
    answers=[]
    for column in (0,1):
        order=e[np.lexsort((e[:,2],e[:,column]))]
        idx=np.flatnonzero(np.r_[True,np.diff(order[:,column].astype(np.int64))!=0])
        if len(idx)<k:continue
        idx=idx[np.argsort(order[idx,2],kind='stable')]
        if len(idx)>k and order[idx[k-1],2]==order[idx[k],2]:continue
        idx=idx[:k]
        nxt=idx[idx+1<len(e)]
        if np.any((order[nxt,column]==order[nxt+1,column])&(order[nxt,2]==order[nxt+1,2])):
            continue
        ans=certificate(n,order[idx],count,length)
        if ans['status']!='certified':continue
        if width is not None:
            g=ans['group'];t=ans['time']
            valid=set(map(tuple,e.tolist()))
            ok=True
            rows=np.lexsort((t,g))
            for row in np.split(rows,np.flatnonzero(np.diff(g[rows]))+1):
                for a,i in enumerate(row):
                    for b in range(a+1,len(row)):
                        j=row[b];lag=t[j]-t[i]
                        if lag>width-4:break
                        if (i,j,lag)not in valid:ok=False;break
                    if not ok:break
                if not ok:break
            if not ok:continue
        answers.append(ans)
    if not answers:
        if initial['status']=='certified':
            raise ArithmeticError('lost global certificate')
        return dict(status='not_certified',cost=-1,group=np.full(n,-1,int),time=np.full(n,-1,int))
    for other in answers[1:]+([initial] if initial['status']=='certified' else []):
        if not all(np.array_equal(other[k],answers[0][k])for k in ['cost','time','group']):
            raise ArithmeticError('incompatible optimality proofs')
    return answers[0]
