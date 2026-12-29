"""Outcome-free checkerboard design and exact last-round repair.
The input must already have non-adjacent flashes in the first two rounds.
Order columns according to positions on the physical display, row by row.
"""
from itertools import combinations
from dataclasses import dataclass
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from partition_repair import slots,incidence,edits


def checker(n=6):
    """Three orthogonal partitions with no orthogonal nearest-neighbor coflash.

    The color coefficient rows (1,1),(1,2),(2,3) have pairwise determinants
    1, 1 and -1, so any pair of colors specifies one key for every modulus.
    All horizontal and vertical increments are nonzero for n >= 4.
    Each two-round boundary necessarily has one immediate repetition in
    ANY such pairwise orthogonal system: terminal and initial colors meet.
    """
    if not isinstance(n,int)or n<4:raise ValueError('square grid with n >= 4 required')
    r,c=divmod(np.arange(n*n),n)
    return incidence(np.stack([r+c,r+2*c,2*r+3*c])%n,n)


def neighbors(n):
    for i in range(n*n):
        if i%n<n-1:yield i,i+1
        if i//n<n-1:yield i,i+n


def count_side(a):
    v=np.asarray(a)
    slots(v)
    return sum(int(v[:,i].astype(int)@v[:,j].astype(int))for i,j in neighbors(len(v)//3))


def tally(a):
    """Uniform binary-role benchmark, not achieved spelling accuracy."""
    z=slots(a);n=len(a)//3
    _,counts=np.unique(z.T,axis=0,return_counts=True)
    m=np.asarray(a,dtype=int)
    shared=(m.T@m)[np.triu_indices(n*n,k=1)]
    return dict(keys=n*n,distinct=len(counts),aliased_keys=int(counts[counts>1].sum()),
                worst=int(counts.max()),minimum_distance=int(2*(3-shared.max())),
                side_coflashes=count_side(m),
                immediate=int(((z[:-1]==n-1)&(z[1:]==0)).sum()),
                uniform_ceiling=len(counts)/(n*n))


@dataclass(frozen=True)
class Checked:
    layout:np.ndarray
    changed:int
    transitions:int
    movement:int
    value:int
    lower_bound:int


def solve(a,timing_first=False):
    """Minimize edits or transition table changes first, then the other, then movement.

    No new immediately repeated key. Only a proven optimal integer solution is
    returned; a provably impossible board returns None. Requires scipy.milp.
    """
    x,y,t=slots(a)
    n=len(a)//3;N=n*n
    side=list(neighbors(n))
    if any(np.any(x[i]==x[j])or y[i]==y[j]for i,j in side):return None
    # Each variable i*n+c selects final slot c for key i.
    size=N*n+N
    unit=1+N*(n-1)
    big=(N+1)*unit
    weight_e,weight_d=(unit,big)if timing_first else (big,unit)
    k=np.tile(np.arange(n),N);o=np.repeat(t,n)
    obj=np.r_[(k!=o)*weight_e+abs(k-o),np.full(N,weight_d)]
    hi=np.r_[np.ones(N*n),np.full(N,n)]
    hi[n*np.flatnonzero((y==n-1)&(t!=0))]=0
    r=[];v=[];j=[];lo=[];up=[]
    def row(pos,lower,upper,slack=None):
        c=len(lo);lo.append(lower);up.append(upper)
        for ix in pos:r.append(c);v.append(1.);j.append(int(ix))
        if slack is not None:r.append(c);v.append(-1.);j.append(int(slack))
    for i in range(N):row(range(n*i,n*i+n),1,1)
    prefixes=x*n+y
    for h in range(n):
        row(range(h,N*n,n),n,n)
        for p in np.unique(prefixes):
            keys=np.flatnonzero(prefixes==p)
            if len(keys)>1:row(keys*n+h,0,1)
        for i,l in side:row([n*i+h,n*l+h],0,1)
        for b in range(n):
            idx=np.flatnonzero(y==b)
            row(idx*n+h,-np.inf,int((t[idx]==h).sum()),N*n+b*n+h)
    A=coo_matrix((v,(r,j)),shape=(len(lo),size)).tocsc()
    ans=milp(obj,integrality=np.ones(size),bounds=Bounds(np.zeros(size),hi),
             constraints=LinearConstraint(A,lo,up),options={'mip_rel_gap':0.0})
    if ans.status==2:return None
    if not ans.success or ans.mip_gap>1.e-10:raise RuntimeError('solver could not certify optimality')
    if abs(ans.x-np.rint(ans.x)).max()>1.e-6:raise ArithmeticError('non-integral result')
    u=ans.x[:N*n].reshape(N,n).argmax(1)
    c=incidence(np.stack([x,y,u]),n)
    e,d,m=edits(a,c)
    value=e*weight_e+d*weight_d+m
    if abs(value-ans.fun)>1.e-4 or abs(value-ans.mip_dual_bound)>1.e-4:
        raise ArithmeticError('inconsistent certificate')
    if count_side(c) or ((y==n-1)&(t!=0)&(u==0)).any():
        raise ArithmeticError('invalid layout')
    return Checked(c,e,d,m,value,round(ans.mip_dual_bound))


def main():
    import json
    parser=argparse.ArgumentParser(description='Labels must be in physical row-major order.')
    parser.add_argument('input',type=Path,help='CSV of binary incidence, no header')
    parser.add_argument('output',type=Path,help='new CSV')
    parser.add_argument('--timing-first',action='store_true')
    args=parser.parse_args()
    board=np.loadtxt(args.input,delimiter=',')
    sol=solve(board,args.timing_first)
    if sol is None:raise SystemExit('Infeasible with the first two rounds fixed.')
    with args.output.open('x')as f:np.savetxt(f,sol.layout,fmt='%d',delimiter=',')
    print(json.dumps(dict(before=tally(board),after=tally(sol.layout),changed=sol.changed,
                          transition_excess=sol.transitions,movement=sol.movement,
                          optimum=sol.value,lower_bound=sol.lower_bound)))


if __name__=='__main__':main()
