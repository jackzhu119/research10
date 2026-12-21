"""S117. Timestamp coefficients for the controller mean and raw second moment.

For an occupied sign with r retained samples, its moment is an equal-weight
average with the latest contribution set to zero if r<L. The average over
signs divides by the number of occupied signs, even for r=1.

Witness for two candidate writes, with a sign P holding p>=2.
* If p=L, writing to P removes its oldest positive coefficient.
* If 2<=p<L and n<L, P's last old sample survives and becomes positive.
* If n>=L, writing to P deletes a positive old coefficient.
Any other action leaves the witness in P present or absent as it was.
This separates P from both alternatives. A write to Q differs from no write:
n>=2 supplies a positive new coefficient; n=1 with Q nonempty activates the
old last or evicts the oldest; n=1 with Q empty halves P's contribution.
Thus H and HH distinguish {1,2} and {1,2,no write}, respectively. HV can
apply the same argument separately on the two pairs. A pair with p=q=0
cannot distinguish the first sign. Full replacement after two singleton
sign histories is another exception. See classification() for all boundaries.

Distinct coefficient rows give unequal means except on a proper hyperplane.
Condition on a fixed length and address pattern whose original samples have
an absolutely continuous joint law. For positive finite SD, distinct affine
maps agree at at most one next input per differing coordinate. A continuous
conditional next input avoids the exceptional value almost surely. A finite
union over allowed lengths and addresses preserves this conclusion. It does
not imply unique answers with rounding, saturation, singular signals,
hidden prehistory, arbitrary atoms or HH vertical names. A missing buffer
has a separate default SD, not the SD inferred from its zero coefficient row.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import csv,sys

PAIRS=tuple(combinations(range(3),2))
def queues(L,p,q,n,k):
    """Literal queues in the timestamp space P, Q, then new. Integer numerator over a common divisor."""
    by=[list(range(p)),list(range(p,p+q))]
    if k<2:by[k].extend(range(p+q,p+q+n))
    a,b=[z[-L:] for z in by]
    num=[0]*(p+q+n)
    for z,other in [(a,b),(b,a)]:
        for i in (z if len(z)==L else z[:-1]):num[i]=max(1,len(other))
    den=max(1,len(a))*max(1,len(b))*(2 if a and b else 1)
    return num,den

def intervals(L,p,q,n,k):
    """Independent contiguous-interval formula. One entry per nonzero typed timestamp segment."""
    r=(p,q);off=(0,p);out=[]
    occupied=sum(c>0 or j==k for j,c in enumerate(r))
    for j,a in enumerate(r):
        after=n if k==j else 0
        count=a+after
        # The retained retroactive zeros are never dropped from the divisor.
        lower=max(count-L,0)
        upper=count-int(count<L)
        den=min(count,L)*occupied
        if lower<min(a,upper):out.append((off[j]+lower,off[j]+min(a,upper),den))
        if max(a,lower)<upper:out.append((p+q+max(a,lower)-a,p+q+upper-a,den))
    return tuple(sorted(out))

def classification(L,p,q,n):
    """Equality of coefficient rows for (write P,write Q), (P,none), (Q,none)."""
    if not (L>=2 and 0<=p<=L and 0<=q<=L and n>=1):raise ValueError('Invalid occupancy')
    return (p==q==0 or (p==q==1 and n>=L),
            p==0 and q<=1 and n==1,
            q==0 and p<=1 and n==1)

def check(L,p,q,n,dense=False):
    i=[intervals(L,p,q,n,k) for k in range(3)]
    code=classification(L,p,q,n)
    assert tuple(i[a]==i[b] for a,b in PAIRS)==code,(L,p,q,n,i,code)
    if dense:
        for k in range(3):
            num,den=queues(L,p,q,n,k)
            check=[0]*(p+q+n)
            for a,b,d in i[k]:
                assert den%d==0
                check[a:b]=[den//d]*(b-a)
            assert check==num,(L,p,q,n,k,check,num)
    if max(p,q)>=2:assert not any(code)
    return code

def boundary(L):
    """Check every occupancy and both sides of its fill boundary, in either sign."""
    checks=0
    for p in range(L+1):
        for q in sorted({0,1,2,L//2,L-1,L}):
            for n in sorted({1,2,L-1,L,L+1,L-p-1,L-p,L-p+1,L-q-1,L-q,L-q+1}):
                if n<1:continue
                for a,b in [(p,q),(q,p)]:check(L,a,b,n);checks+=1
    return checks

def exhaustive(L):
    total=defaultdict(int)
    for p in range(L+1):
        for q in range(L+1):
            for n in range(1,L+2):
                code=check(L,p,q,n,True)
                total[max(p,q)>=2,code]+=1
    return total

def grouped(L):
    total=defaultdict(int)
    for p,wp in [(0,1),(1,1),(2,L-2),(L,1)]:
        for q,wq in [(0,1),(1,1),(2,L-2),(L,1)]:
            for n,wn in [(1,1),(2,L-2),(L,1),(L+1,1)]:
                if not wp*wq*wn:continue
                code=check(L,p,q,n)
                total[max(p,q)>=2,code]+=wp*wq*wn
    assert sum(total.values())==(L+1)**3
    return total

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/'occupancy.csv').open('w') as f,(dest/'checks.csv').open('w') as g:
        w=csv.writer(f);v=csv.writer(g)
        w.writerow(['capacity','at_least_two','p_q','p_skip','q_skip','triples'])
        v.writerow(['capacity','mode','triples','supported','supported_equal','additional_checks'])
        for L in [*range(2,25),39,234,250,468,703,750,937]:
            total=grouped(L)
            full=L<=24
            if full:assert total==exhaustive(L)
            s=0 if full else boundary(L)
            for (ok,c),count in sorted(total.items()):w.writerow((L,int(ok),*map(int,c),count))
            valid=sum(t for (ok,c),t in total.items() if ok)
            equal=sum(t for (ok,c),t in total.items() if ok and any(c))
            assert equal==0 and valid==((L+1)**2-4)*(L+1)
            v.writerow((L,'literal' if full else 'case_counts',sum(total.values()),valid,equal,s))
            if L>=39:print(L,valid,equal,s)
if __name__=='__main__':run(Path(sys.argv[1]))
