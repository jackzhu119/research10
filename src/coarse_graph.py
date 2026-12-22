"""S204. Lower bounds from partially observed outcomes, for all cost ratios.

The finite model is a bipartite relation. Under request + we observe row
x with probability p_x. Under request - we observe column y with probability
q_y. A complete path has two possible readouts. A path yielding x can
also yield y only if x~y. Each observation individually must be possible,
even if no row/column with observed mass is compatible. The relaxation
allows a separate one-sided path (e.g. an unobserved timeout) for such cases.
Edges must over-approximate possible joint readouts for lower bounds.
Attainability refers only to this relaxation. We do not assume a crossover
trial with identical physiology or that a different instruction would have
preserved the data. Readouts are two ways of censoring the SAME full path.

For a price z>=0, H(z) = max_A p(A)-z q(N(A)) where N is the neighbor set.
The complete-observation test 'x belongs to A' certifies this difference or
more for any feasible pair of full laws. A single feasible pair attains
the lower bound simultaneously for all prices. The generic recursion is
closely related to the graph entropy algorithm OptProb of Bhagoji et al.,
ICML 2021, Algorithm 1 (catalog/decision_precedents.tsv). No claim to a
new general flow or binary comparison theorem.

Construction and proof. At any residual graph with row mass P, column mass
Q, discard zero-weight vertices. If one side is empty use exclusive paths.
For positive sides choose a maximizing cut A at r=P/Q. Its value is >=0.
If zero, max-flow/min-cut gives row p, column r*q on edges, as every subset
is covered. Use this flow and the same flow divided by r as the two path
laws. Its optimal testing difference at price z is (P-zQ)_+, attained by
all rows or none. When positive, split into (A,N(A)) and the complementary
induced graph. The row and column weights are unchanged. Both children have
strictly fewer vertices. Cross-edges go only from low-ratio rows to high-
ratio columns. The split preserves the sum of optimal price differences:

* For z>=r, any C can be replaced by C intersect A without loss. From
  optimality of A against C union A we have
  p(C minus A) <= r q(N(C) minus N(A)).
  Hence it never pays to add those rows or to select any in the complement.
* For z<=r, take C union A instead. Comparing A to C intersect A gives
  p(A minus C) >= r q(N(A) minus N(C intersect A)) >= r q(N(A) minus N(C)).
  Thus all of A can be taken, and is optimal in its own child.

By induction, concatenate the child paths. Their price differences equal
H for every z. Equivalently the ratio of each final block labels its rows
and columns, with row ratio <= column ratio on every allowed edge, and
equality wherever both path laws overlap. A leaf of masses P,Q represents
a binary experiment outcome of masses P,Q. This single least informative
pair minimizes equal-prior mutual information (and all binary Bayes test
advantages). One direct proof for information is by log scores: the row
probability floor f=P/(P+Q) never exceeds the adjacent column ceiling g.
A valid forecast on a full path can take any value in [f,g]. Therefore
0.5 E_p log2(2f)+0.5 E_q log2(2(1-g)) is a lower bound on path information.
At the constructed pair equality holds. All entropy terms with zero
probability have value zero. An arbitrary held-out certificate is a
lower bound in expectation, not a finite-sample confidence limit.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import log2
import networkx as nx
import numpy as np

def masses(p,q):
    p=np.asarray(p);q=np.asarray(q)
    for v in (p,q):
        if v.ndim!=1 or v.dtype.kind not in 'iu' or len(v)==0 or min(v)<1:raise ValueError('positive counts')
    a,b=sum(map(int,p)),sum(map(int,q))
    return [int(x)*b for x in p],[int(y)*a for y in q],a*b

def bits(p,q):
    return sum(z*log2(2*z/(p+q)) for z in (p,q) if z>0)/2

def information(blocks):
    return sum(bits(p,q) for p,q in blocks)/sum(p for p,q in blocks)

def test_curve(blocks,num,den=1):
    return sum(max(0,den*p-num*q) for p,q in blocks)

def network(p,q,edges,num,den):
    """Integer capacities. Source-to-row cost den*p, column-to-sink num*q."""
    G=nx.DiGraph()
    huge=1+den*sum(p)+num*sum(q)
    for i,x in enumerate(p):G.add_edge('source',('x',i),capacity=den*x)
    for j,y in enumerate(q):G.add_edge(('y',j),'sink',capacity=num*y)
    for i,j in zip(*np.nonzero(edges)):G.add_edge(('x',int(i)),('y',int(j)),capacity=huge)
    return G

def flow_price(p,q,edges,num=1,den=1):
    p,q,total=masses(p,q)
    G=network(p,q,edges,num,den)
    return den*total-nx.maximum_flow_value(G,'source','sink',flow_func=nx.algorithms.flow.dinitz)

@dataclass
class Leaf:
    I:tuple
    J:tuple
    P:int
    Q:int
    # Each (row, column, positive-request mass, negative-request mass)
    paths:list

def solve(p,q,edges):
    p,q,total=masses(p,q)
    edges=np.asarray(edges,bool)
    if edges.shape!=(len(p),len(q)):raise ValueError
    leaves=[]
    pending=[(tuple(range(len(p))),tuple(range(len(q))))]
    while pending:
        I,J=pending.pop()
        a=[p[i] for i in I];b=[q[j] for j in J]
        P,Q=sum(a),sum(b)
        if not P or not Q:
            paths=[(i,None,p[i],0) for i in I]+[(None,j,0,q[j]) for j in J]
            leaves.append(Leaf(I,J,P,Q,paths));continue
        G=network(a,b,edges[np.ix_(I,J)],P,Q)
        cut,(s,t)=nx.minimum_cut(G,'source','sink')
        if cut==P*Q:
            z,f=nx.maximum_flow(G,'source','sink',flow_func=nx.algorithms.flow.edmonds_karp)
            assert z==cut
            paths=[]
            for h,i in enumerate(I):
                for (_,j),mass in f['x',h].items():
                    if mass:paths.append((i,J[j],F(mass,Q),F(mass,P)))
            leaves.append(Leaf(I,J,P,Q,paths))
        else:
            assert cut<P*Q
            for S in (t,s):
                child=tuple(i for h,i in enumerate(I) if ('x',h) in S),tuple(j for h,j in enumerate(J) if ('y',h) in S)
                if not 0<sum(map(len,child))<len(I)+len(J):raise ArithmeticError
                pending.append(child)
    return leaves

def certify(leaves,p,q,edges):
    p,q,total=masses(p,q)
    x=[0]*len(p);y=[0]*len(q)
    lo={};hi={}
    for w in leaves:
        for i in w.I:lo[i]=F(w.P,w.P+w.Q)
        for j in w.J:hi[j]=F(w.P,w.P+w.Q)
        for i,j,a,b in w.paths:
            assert min(a,b)>=0 and a*w.Q==b*w.P
            if i is not None:x[i]+=a
            if j is not None:y[j]+=b
            if a and b:assert edges[i,j]
    assert x==p and y==q
    assert all(lo[i]<=hi[j] for i,j in zip(*np.nonzero(edges)))
    return [(w.P,w.Q) for w in leaves]
