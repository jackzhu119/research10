"""S371. Fixed pair margins force a sharp tradeoff with single Gini.

Write U for a uniform multiset shuffle, X for a path law with every
one- and two-coordinate marginal fixed to U. Use G for total normalized
single-symbol Gini. Let q_h=U(next | h), r_h=X(next | h), where h is
an observed prefix, and write c=K/(K-1). Then
 G(U)-G(X)=c sum_h X(h)||r_h-q_h||^2.
Indeed q_h is an affine function of the past indicators (inventory
fractions). The summed squared error against it has identical expectation
under the two laws by the margin constraints. Subtract the conditional
Bayes error by orthogonal projection. Zero-probability histories are
weighted zero. Equality forces r_h=q_h everywhere visited, hence X=U
by induction. This is also the exact single-information cost at K=2.
The same projection argument works for any linear forecast of the
relevant indicators under a comparison law with fixed second moments.

Local frontier. Let x0 be uniform path masses, let A x = A x0 encode
the margins, N an orthonormal basis of ker A. Let T x give child masses.
At a prefix h put R_h x=(Tx)_h-q_h X(h). Then
 Q = c sum_h R_h' R_h / U(h)
is positive definite on ker A by the same induction. For the overlapping
pair reward J, every prefix missing a word under U is uninformative for
every feasible law. The others have positive masses near x0, so J is
smooth there. Let g be its gradient. Then
   max_{G(U)-G(X)<=b} (J(X)-J(U))
           = sqrt(b) sqrt(g'N(N'QN)^(-1)N'g) + O(b).
Indeed by compactness, uniqueness and continuity feasible X approach
U. For d=X-U, G cost is d'Qd+O(||d||^3), so ||d||=O(sqrt b).
The upper follows by Cauchy and Taylor. A multiple of the indicated
projected inverse applied to g attains it, shrinking the step by a
factor 1-O(sqrt b) to pay for the cubic remainder. If N'g=0 concavity
shows there is no improvement at any budget. If not, a small multiple
of the direction gives strict gain. The square-root statement is for
a fixed nontrivial finite design. No parameter tuning on outcomes.
"""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import null_space
import pandas as pd
from pair_constraints import matrix,transitions,paths,evaluate,diagnostics,COUNTS
from assignment_cones import masses
from overlap_capacity import reward
from measure_source import ROOT

def terms(a,k):
    A=matrix(a,k,'allpairs');x0=np.ones(len(a))/len(a)
    T=transitions(a,k);M=masses(a,k,2)
    D=sp.kron(sp.eye(T.shape[0]//k),np.ones((1,k)),format='csr')
    q=T@x0;h=D@q;L=D@T
    R=T-sp.diags(q/np.repeat(h,k))@D.T@L
    c=k/(k-1)
    Q=c*(R.T@sp.diags(1/np.repeat(h,k))@R).toarray()
    v=(M@x0).reshape(-1,k*k)
    g=M.T@((reward(v)[:,None]/(k*k*v))**2).ravel()
    return A,x0,Q,g,R,L
def slope(a,k):
    A,x0,Q,g,R,L=terms(a,k)
    N=null_space(A)
    n=N.shape[1]
    if n:
        q=N.T@Q@N
        assert np.linalg.eigvalsh(q)[0]>1.e-9
        v=N@np.linalg.solve(q,N.T@g)
    else:v=np.zeros_like(g)
    norm=np.sqrt(max(0.,g@v))
    return n,norm,v
def run():
    out=ROOT/'results/S371';out.mkdir(exist_ok=True)
    rows=[]
    for counts in COUNTS+[(3,3),(4,3),(5,3)]:
        a=paths(counts);k=len(counts)
        n,norm,v=slope(a,k)
        A,x,Q,g,R,L=terms(a,k)
        tag='-'.join(map(str,counts))
        base=diagnostics(a,k,x)
        common=dict(counts=tag,free_dimension=n,slope=norm,uniform=base['pair'])
        if norm<1.e-8:
            assert counts in [(8,2),(3,3)]
            rows.append(common)
            continue
        assert np.linalg.norm(A@v)<1.e-8
        v/=max(-v/x)
        cost=lambda y:k/(k-1)*sum(np.sum((R@y).reshape(-1,k)**2,axis=1)/(L@y))
        for h in [.5,.0625,1/256,1/4096]:
            y=x+h*v
            assert np.all(y>0)
            s=diagnostics(a,k,y);u=cost(y);gain=s['pair']-base['pair']
            err=abs(base['gini']-s['gini']-u)
            assert err<1.e-8 and s['allpairs']<1.e-9
            if h==1/4096:assert abs(gain/np.sqrt(u)/norm-1)<.005
            rows.append(dict(**common,relative_step=h,information=gain,gini_cost=u,
                guess_rate=s['guess']-base['guess'],ratio=gain/np.sqrt(u),identity_error=err))
    t=pd.DataFrame(rows);t.to_csv(out/'frontier.csv',index=False)
    print(t.groupby('counts').head(1)[['counts','free_dimension','slope','information','gini_cost','guess_rate']].round(6).to_string(index=False))
    print('identity',t.identity_error.max())
if __name__=='__main__':run()
