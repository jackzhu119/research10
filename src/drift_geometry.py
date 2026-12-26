"""S303. Shift-invariant repeated-panel estimator and null variance.

Use ordered slots 1..5 on the trial index space V=1^perp. Let D_f
for a pair f denote the indicator that the trials of that pair are
equal and those of the complementary triple are equal, composed with
orthogonal centering in each slot. Thus on centered slot vectors z:
  D_{ab} = (z_a . z_b) sum_j z_cj z_dj z_ej.
For item coordinates x,x,y,y,y, put a=(3,3,-2,-2,-2)/6. The target
trial tensor is Q=sum_f q_f D_f / T^2 with q_{ij}=a_i+a_j. Summing
over the two item coordinates gives F after within-cell centering.
Indeed q for the three types of pairs equals 1, 1/6, -2/3 respectively.
All identities below hold for arbitrary zero-sum a. This matters
because permuting slots does not leave the space of these tensors.

For an ordered assignment c of slots to occurrences, consider
trial-index coefficient tensors centered separately in each slot and
zero when two slots use the same trial and occurrence. Denote the
orthogonal projection onto this space by Pi_c. Equality of filled
occurrence slots means the same measured cell, so zero there enforces
multi-affinity in cells. Centering enforces shift invariance.
With >=3 slots in any one occurrence Pi_c Q=0: each D_f uses only
two trial positions before centering and hence repeats a cell, while
centering can be dropped against tensors in the projected space.
Likewise double occupancies must connect the pair to the triple.

With singleton and double occupancies only, Pi_c factors into ordinary
centering at singleton slots and a matrix projection B for each double.
For centered inputs u,v, off the diagonal B(u,v)_{ij} is
 u_i v_j + h (u_i v_i+u_j v_j) - g (u.v),
 h=1/(T-2), g=h/(T-1). On the diagonal set zero. This has row and
column sums zero, and the removed part is additive plus a diagonal
matrix, hence orthogonal to the retained subspace.
For pair ab and triple cde, write P_f=D_f(z), M=sum_i prod_s z_si.
Direct sums over i!=j give the two projection formulas
 collision ac: P_ab + h P_de + g P_ac - T h M
 collisions ac,bd: P_ab + h(P_ce+P_de) + h^2(P_ac+P_bd) - T(T-1)h^2 M.
All other collision configurations on this particular split vanish.

Summing over occurrence assignments within a fixed occupancy profile
cancels M because sum q_f=0. For a given edge f the sum of q_e on
edges e disjoint from f is -2 q_f, and over edges sharing exactly one
index it is q_f. Therefore the *average* Pi_c restricted to Q is
lambda_j times identity for j pairs of collisions:
 0: 1.
 1: among 10 pairings 6 cross, each disjoint edge is used twice
    and each intersecting edge once, giving (6-4h+g)/10.
 2: among 15 matchings 6 cross, each disjoint edge occurs 4 times
    and each intersecting edge twice, giving (6-8h+2h^2)/15.
The numbers of assignments are N_0=(R)_5, N_1=10(R)_4, N_2=15(R)_3
with falling factorials. Define L=sum_j N_j lambda_j. Thus the sum of
all projected terms divided by L has mean exactly the target. Its
possible sizes are R>=3 for T>=4, R>=4 for T=3. At T=3,R=3 the
projection onto every valid collision-free subspace is zero. The
rank calculation tests whether this barrier also holds when the
estimator class is enlarged. For the centered cubic tensor the
unprojected indicator requires all three slots to be equal, so *any*
collision eliminates its projection and the ordinary three-distinct
estimator already has the analogous form.

Optimality. At zero signal let each cell's error have common arbitrary
covariance C after item centering. A multi-affine, invariant homogeneous
rule is a family of tensors A_c in the ranges of Pi_c, with item
indices attached to each of its five slots. Use the fully symmetric
coefficient representation across ordered slots, including item legs.
Unbiasedness for every panel requires sum_c A_c=Q (now with the fully
symmetrized item tensor). The candidate Pi_c Q/L lies in those ranges.
Its difference from any alternative is orthogonal to it since
 sum_c <Pi_c Q,A_c-Pi_c Q/L> = <Q,sum_c(A_c-Pi_c Q/L)>=0.
This also holds with C^{tensor 5} on item indices because projections
act only on trials. At the null each product uses distinct cells, so
two products have zero expectation unless their cell sets coincide,
and the variance is 5! times the resulting sum of squared norms.
Consequently the projected rule attains minimum null variance within
this class, with variance proportional to ||Q||^2/L. Lower degrees
of multi-affine rules are orthogonal at the null. The ratio relative
to five distinct occurrences is N_0/L for R>=5 and nonzero null
variance. This statement requires neither Gaussian errors nor equal
higher moments. No general variance comparison away from the null.
"""
from itertools import product,combinations
import numpy as np
import pandas as pd
from pathlib import Path
from drift_moment import split,expansion,factors,mass,edges,weights

def matrix(x,y):
    t=len(x)
    b=x[:,None]*y[None,:]+(x*y)[:,None]/(t-2)+(x*y)[None,:]/(t-2)-(x@y)/((t-2)*(t-1))
    np.fill_diagonal(b,0.)
    return b

def direct(v,c,pair):
    # Reference contraction with the collision-free matrix projections.
    q=split(pair,c)
    if q is None:return 0.
    (a,b,f,g,h),k=q
    m=matrix(v[a],v[f])if k else np.outer(v[a],v[f])
    n=matrix(v[b],v[g])if k==2 else np.outer(v[b],v[g])
    return np.sum((m*n)@v[h])
def term(v,f):
    if f is None:return v.prod(0).sum()
    rest=[k for k in range(5)if k not in f]
    return v[list(f)].prod(0).sum()*v[rest].prod(0).sum()

def validate():
    rng=np.random.default_rng(303)
    stats=[]
    # Ordered representatives for every matching of each type.
    for t in (3,4,5,9,40):
        for z in range(12):
            v=rng.normal(size=(5,t))
            v-=v.mean(-1,keepdims=True)
            a=rng.normal(size=5);a-=a.mean()
            scores={pair:sum(a[i]for i in pair)for pair in edges}
            Q=sum(u*term(v,f)for f,u in scores.items())
            checks=[[],[],[]];worst=0.
            for c in words():
                u=0.
                for f in edges:
                    r=direct(v,c,f)
                    s=sum(w*term(v,p)for p,w in expansion(t,f,c))
                    worst=max(worst,abs(s-r))
                    u+=scores[f]*r
                checks[5-len(set(c))].append(u)
            pe=max(abs(np.array([np.mean(r)for r in checks])-Q*factors(t)))
            assert worst<1.e-9 and pe<1.e-9
            stats.append(dict(T=t,draw=z,expansion=worst,eigen=pe))
    return pd.DataFrame(stats)
def words():
    def f(u):
        if len(u)==5:
            yield u
            return
        for i in range(max(u,default=-1)+2):
            if u.count(i)<2:yield from f(u+(i,))
    return list(f(()))
if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'results/S303';out.mkdir(exist_ok=True)
    a=validate().groupby('T').agg(draws=('draw','size'),entry_error=('expansion','max'),eigen_error=('eigen','max'))
    a.to_csv(out/'projection.csv')
    print(a.to_string())
    rows=[]
    for t,r in product([3,4,5,9,18,30,50,100,1000],[2,3,4,5,6,8,10,15,30]):
        w=mass(t,r);L=w.sum()
        rows.append(dict(T=t,R=r,total=L,distinct=w[0],one_collision=w[1],two_collisions=w[2],
                         ratio=w[0]/L if w[0]and L else np.nan))
    pd.DataFrame(rows).to_csv(out/'normalizers.csv',index=False)
