"""Prospective counterbalancing for independent cue trials or intact runs.

items [N,L]: N participants, L item slots in each row. Integer or Unicode
item names. items [N,L,W] treats each W-element string as an indivisible
item. Reorder only BEFORE acquisition, never move measured EEG. Do not put
training and evaluation participants in the same balance block. The output
schedule, seed and other participants' answers are not decoder inputs.

König's bipartite line coloring theorem gives L disjoint matchings after
splitting each label into vertices of degree L and one remainder and padding
with dummy people. Each label occurs floor(total/L) or ceil(total/L) times
at every position. This minimizes both sums n*(n-1) and n*log(n) at the
cell level by convexity, for the item labels used here. Accordingly, the
design minimizes empirical ordinal mutual information and maximizes the
fraction of matched pairs differing in their requested items. This is
neither a clinical effect nor a guarantee against sequence-level inference.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def encode(x):
    x=np.asarray(x)
    if x.ndim not in (2,3) or min(x.shape)<1 or len(x)<2 or x.dtype.kind not in 'iuU':
        raise ValueError('Expected at least two complete rows of integer or Unicode items')
    if x.dtype.kind=='U'and np.any(x==''):raise ValueError('Missing item')
    n,L=x.shape[:2]
    names,index=np.unique(x.reshape(n*L,-1),axis=0,return_inverse=True)
    return names,index.reshape(n,L)


def hist(z):
    k=int(z.max())+1
    return np.array([np.bincount(a,minlength=k)for a in z])


def xlog(x):
    a=np.asarray(x,dtype=float)
    return a*np.log2(np.where(a>0,a,1.))


def nonnegative(v):
    if abs(v)<1.e-13:return 0.
    if v<0:raise ArithmeticError('Negative information')
    return float(v)


def observed(x):
    """Pooled probabilities, uniform over people and observed positions."""
    _,z=encode(x)
    n,L=z.shape
    counts=hist(z.T)
    total=counts.sum(0)
    pairs=n*(n-1)*L
    c=int((counts*(counts-1)).sum())
    value=(xlog(counts).sum()-L*xlog(total/L).sum())/(n*L)
    return dict(information=nonnegative(value),copy=c/pairs,support=1.-c/pairs,
                oracle=float(counts.max(1).sum()/(n*L)),prior=float(total.max()/(n*L)),
                max_range=int(np.ptp(counts,axis=0).max()),collisions=c)


def references(x):
    """Integer optimum and exact independent random origin expectation."""
    _,z=encode(x)
    n,L=z.shape
    per=hist(z)
    count=per.sum(0)
    q,b=np.divmod(count,L)
    minimum=int(((L-b)*q*(q-1)+b*(q+1)*q).sum())
    ceiling=1.-minimum/(n*(n-1)*L)
    cost=(L-b)*xlog(q)+b*xlog(q+1)
    best=nonnegative((cost.sum()-L*xlog(count/L).sum())/(n*L))
    p=per/L
    eg=0.
    for probs in p.T:
        # At one position, every person's independent random origin gives
        # a Bernoulli indicator. Counts in other slots need not be independent.
        h=np.ones(1)
        for t in probs:h=np.convolve(h,[1.-t,t])
        eg+=h@xlog(np.arange(n+1))
    avg=nonnegative((eg-xlog(count/L).sum())/n)
    ecopy=np.sum(p.sum(0)**2-(p*p).sum(0))/(n*(n-1))
    return dict(min_information=best,min_collisions=minimum,max_support=ceiling,
                independent_information=avg,independent_support=float(1.-ecopy),
                balanced_lookup_upper=float((q+(b>0)).max()/n))


def plan(x,seed=None):
    """One perfect matching per column. Preserve entire item multisets."""
    x=np.asarray(x)
    labels,z=encode(x)
    n,L=z.shape
    r=np.random.default_rng(seed)
    count=np.bincount(z.ravel())
    amount=(count+L-1)//L
    tag=np.repeat(np.arange(len(labels)),amount)
    m=len(tag)
    # Sparse edge counts avoid constructing a participants x symbols x
    # positions tensor. Additional participants only fill clone deficits.
    ix=np.argsort(z.ravel(),kind='stable')
    people=[];copies=[]
    start=0;v=0
    for size,clones in zip(count,amount):
        u=ix[start:start+size]//L
        people.extend(r.permutation(u))
        copies.extend(v+np.arange(size)//L)
        v+=clones;start+=size
    missing=L-np.bincount(copies,minlength=m)
    assert (missing>=0).all()and missing.sum()==(m-n)*L
    people.extend(np.repeat(np.arange(n,m),L))
    copies.extend(r.permutation(np.repeat(np.arange(m),missing)))
    edges=csr_matrix((np.ones(m*L,dtype=int),(people,copies)),shape=(m,m))
    if not np.all(edges.sum(1).A1==L) or not np.all(edges.sum(0).A1==L):
        raise ArithmeticError('Expected regular bipartite multigraph')
    choice=np.empty_like(z)
    for t in range(L):
        j=maximum_bipartite_matching(edges,perm_type='column')
        if not np.array_equal(np.sort(j),np.arange(m)):raise ArithmeticError('Matching failed')
        choice[:,t]=tag[j[:n]]
        rows=np.arange(m)
        vals=edges[rows,j].A1
        if not np.all(vals>0):raise ArithmeticError('Missing matching edge')
        edges[rows,j]=vals-1
        edges.eliminate_zeros()
    if edges.nnz:raise ArithmeticError('Leftover exposures')
    if not np.array_equal(np.sort(z,axis=1),np.sort(choice,axis=1)):
        raise ArithmeticError('Participant frequencies changed')
    if np.ptp(hist(choice.T),axis=0).max()>1:
        raise ArithmeticError('Unbalanced columns')
    return labels[choice[:,r.permutation(L)]].reshape(x.shape)


def within_index(x):
    """I(character; position within an intact string), invariant to run order."""
    x=np.asarray(x)
    if x.ndim!=3:raise ValueError('Need intact strings')
    return observed(x.reshape(-1,x.shape[-1]))['information']


def evaluate(x,out):
    x=np.asarray(x);out=np.asarray(out)
    if x.shape!=out.shape:raise ValueError('Design shape changed')
    # Verify actual labels, not only the number of occurrences per label.
    n,L=x.shape[:2]
    for a,b in zip(x.reshape(n,L,-1),out.reshape(n,L,-1)):
        if sorted(map(tuple,a))!=sorted(map(tuple,b)):raise ValueError('Exposure changed')
    theory=references(x)
    a,b=observed(x),observed(out)
    if abs(b['information']-theory['min_information'])>1.e-10 or b['collisions']!=theory['min_collisions']:
        raise ArithmeticError('Integer certificate failed')
    ans=dict(people=n,slots=L,width=1 if x.ndim==2 else x.shape[2],original=a,balanced=b,reference=theory)
    if x.ndim==3:
        old=observed(x.reshape(n,-1))
        new=observed(out.reshape(n,-1))
        floor=within_index(x)
        if abs(within_index(out)-floor)>1.e-10 or min(old['information'],new['information'])<floor-1.e-10:
            raise ArithmeticError('Within-string identity')
        ans.update(character_before=old,character_after=new,within_index_lower=floor)
    return ans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path,help='Local NPZ containing items only')
    p.add_argument('--out',type=Path,help='Private output NPZ, never overwrites an existing path')
    p.add_argument('--seed',type=int,help='Only specify a seed for reproducible demonstrations')
    args=p.parse_args()
    with np.load(args.file,allow_pickle=False)as z:
        if z.files!=['items']:raise ValueError('Expected only items')
        x=z['items']
    out=plan(x,args.seed)
    result=evaluate(x,out)
    if args.out:
        with args.out.open('xb')as f:np.savez_compressed(f,items=out)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
