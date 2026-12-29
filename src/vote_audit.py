"""Offline audit of final-choice invariance under flash-score re-expression.

Give a complete binary incidence matrix A (slots x symbols) and a finite
score for each flash. Both alternative representations are computed without
test labels, fitted parameters or any other command. They require the full
command. Using them as if they were independent single-flash predictions
would change the information available to the evaluator.

A flash vector gives every candidate pair the same score difference as any
vector offset by an element of ker((A[:,1:] - A[:,0:1]).T). The shortest
representative is the orthogonal projection onto that contrast subspace.
Its dimension is checked by integer elimination. Averaging identical rows
is an intermediate operation because every column is constant on identical
rows. Both preserve every option difference, softmax, rank and selected set.
They need not preserve flash AUC. The raw and projected flash scores must
therefore be labelled separately. No change in final decoding is expected.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import numpy as np
from scipy.stats import rankdata
from flash_certificate import template,geometry,split,_vector


@dataclass(frozen=True)
class Record:
    scores:np.ndarray
    votes:np.ndarray
    winners:np.ndarray
    flash:np.ndarray
    candidate:np.ndarray
    twice_inversions:np.ndarray
    radius2:np.ndarray
    unique_masks:int
    rank:int
    rectangular:bool
    energy:np.ndarray
    max_margin_error:float
    max_posterior_error:float
    ties_changed:int
    max_group_error:float
    direct_error:float


def two_axes(unique,counts):
    """Detect two equal-sized partitions with every cross-intersection a singleton."""
    n,p=unique.shape
    h=n//2
    if n%2 or h<2 or p!=h*h or np.ptp(counts) or not (unique.sum(1)==h).all():return None
    matrix=unique@unique.T
    left=(matrix[0]==0);left[0]=True
    if left.sum()!=h:return None
    if not np.array_equal(unique[left].sum(0),np.ones(p)):return None
    if not np.array_equal(unique[~left].sum(0),np.ones(p)):return None
    if not (matrix[left][:,~left]==1).all():return None
    return left


def _confidence(a):
    t=np.exp(a-a.max(-1,keepdims=True))
    return t/t.sum(-1,keepdims=True)


def _auc2(x,a,p):
    ranks2=np.rint(2*rankdata(x,axis=-1)).astype(np.int64)
    return p*(2*len(a)-p+1)-ranks2@a


def _means(x,index,counts):
    return np.stack([np.bincount(index,weights=r,minlength=len(counts))/counts for r in x])


def audit(layout,scores):
    """Return raw, identical-mask mean and minimum-norm views in that order.

    The result axes for scores are methods x input vectors x slots. Candidate
    and flash AUC arrays have the analogous methods x vectors x candidate shape.
    For the actual key, take that candidate's entry AFTER running the audit.
    The tolerance 1e-10 follows the archived full-command tie rule. For new
    inputs the margin and tie diagnostics reveal numerical disagreement.
    """
    a=template(layout)
    p,m,_,bound=geometry(a)
    x=np.atleast_2d(_vector(scores,len(a)))
    unique,ids,freq=np.unique(a,axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    means=_means(x,ids,freq)
    aggregate=means[:,ids]
    v,n,r=split(a,x)
    v2,_,r2=split(a,aggregate)
    if r!=r2:raise ArithmeticError('Incompatible ranks')
    sym=_means(v,ids,freq)[:,ids]
    # Enforce exact equality across occurrences with identical rows.
    nested=max(float(np.max(abs(v-v2))),float(np.max(abs(v-sym))))
    left=two_axes(unique,freq)
    direct_error=0.
    if left is not None:
        b=means.copy()
        for c in (left,~left):
            b[:,c]-=b[:,c].mean(-1,keepdims=True)
        direct_error=float(np.max(abs(b[:,ids]-sym)))
        if r!=len(unique)-2:raise ArithmeticError('Unexpected row/column rank')
        sym=b[:,ids]
    z=np.stack([x,aggregate,sym])
    votes=z@a
    votes=votes-votes.mean(-1,keepdims=True)
    if not np.isfinite(votes).all():raise ValueError('Vote overflow')
    gap=float(np.ptp(votes-votes[0],axis=-1).max())
    weights=_confidence(votes)
    prob=float(np.max(abs(weights-weights[0])))
    winners=votes>=votes.max(-1,keepdims=True)-1.e-10
    # Conventional tolerance used only to mark numerical ties.
    i,j=np.triu_indices(a.shape[1],1)
    d=votes[...,i]-votes[...,j]
    order=(d>1.e-10).astype(int)-(d< -1.e-10).astype(int)
    changed=int(np.sum(order!=order[0]))
    credit=winners/winners.sum(-1,keepdims=True)
    nc=a.shape[1]
    ranking=np.zeros_like(votes)
    for l in range(nc):
        dif=votes[...,l,None]-votes
        ranking[...,l]=((dif>1.e-10).sum(-1)+.5*((abs(dif)<=1.e-10).sum(-1)-1))/(nc-1)
    loss2=_auc2(z,a,p)
    flash=1-loss2/(2*p*(len(a)-p))
    pieces=np.stack([x-aggregate,aggregate-sym,sym])
    energy=(pieces**2).sum(-1)
    if not np.isfinite(energy).all():raise ValueError('Energy overflow')
    return Record(z,votes,credit,flash,ranking,loss2,bound,len(unique),r,left is not None,energy,
                  gap,prob,changed,nested,direct_error)


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('input',type=Path,help='NPZ with layout and scores. No labels needed.')
    ap.add_argument('output',type=Path,help='New NPZ. All hypothetical keys included.')
    args=ap.parse_args()
    with np.load(args.input,allow_pickle=False)as z:q=audit(z['layout'],z['scores'])
    with args.output.open('xb')as f:
        np.savez_compressed(f,views=np.array(['original','mask_average','vote_preserving']),**vars(q))
    print(f'{q.unique_masks} masks. Rank {q.rank}. Maximum margin difference {q.max_margin_error:.3g}.')
    print(f'Ordered comparisons changed at the declared precision: {q.ties_changed}.')


if __name__=='__main__':main()
