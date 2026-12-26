"""S301. Documentation of one redundant measurement and exact dimensions.

Without loss of generality let n=p+1 and every p rows of A be
independent. Rescale observations by the nonzero left null vector,
so the mean m ranges over sum m_i=0. Write an unbiased cubic
Taylor term as a symmetric form C. Avoiding the variance of every
observation requires C(i,i,m)=0 for all such m. Thus C(i,i,j)=c_i
independent of j, and on the hyperplane the term with i repeated is
 c_i m_i^3 + 3 c_i m_i^2 sum_{j!=i} m_j = -2 c_i m_i^3.
The rest consists of squarefree triples. Conversely every cube is
available from two independent symmetric measurements of m_i:
X_i and -sum_{j!=i} X_j. Every squarefree term is available by a
direct product. The only relation among these cubes and products
is sum m_i^3=3 sum_{i<j<k} m_i m_j m_k. Indeed a cubic combination
vanishing on the hyperplane is (sum m_i) Q(m) for a quadratic Q.
Vanishing mixed-square coefficients force all diagonal coefficients
of Q equal and each distinct cross term its negative. Thus the rank
is n+C(n,3)-1, losing (n-1)(n-2)/2 dimensions. All one-dimensional
restrictions have >=2 measurements and admit every cubic anyway.
A given linear contrast cubed is available only when its coefficients
have <=2 distinct levels modulo this offset. Restrict to any triple of
coordinates summing to zero. With third as negative sum, the two
mixed cubic coefficients must be equal. This forces two of the three
levels equal. Conversely two levels reduce to a sum over a subset
and its independent negative complementary sum.

Unrestricted centred errors: all quadratic targets for this design
are attainable, since m_i^2=-sum_{j!=i}m_i m_j and cross terms are
available. For a cubic the independent third moments further imply
C(i,i,i)=0, leaving only the squarefree products. More generally, each estimator must be multi-affine in this design:
fix all coordinates but i, which uniquely specifies the noiseless
value of i on the hyperplane. Variation of just observation i under
every two-point law of that mean forces an affine function of i
by matching all secant slopes through the specified point.
"""
from pathlib import Path
from math import comb
from itertools import product
import pandas as pd
from design_estimability import *
out=Path(__file__).resolve().parents[1]/'results/S301'

def vandermonde(n,p):
    return [[t**j for j in range(p)]for t in [0,1,-1,2,-2,3,-3,4][:n]]
def one(p):
    return [list(unit(p,i))for i in range(p)]+[[-1]*p]

def run():
    out.mkdir(exist_ok=True)
    rows=[]
    for sym in (False,True):
        for n in range(2,10):
            a=one(n-1)
            z=dimension(a,3,sym)
            expected=comb(n,3)+(n-1 if sym else 0)
            assert z['estimable']==expected
            assert dimension(a,2,sym)['estimable']==comb(n,2)
            rows.append(dict(n=n,p=n-1,symmetric=sym,predicted=expected,**z))
    pd.DataFrame(rows).to_csv(out/'redundancy.csv',index=False)
    print(pd.DataFrame(rows).query('symmetric')[['n','p','terms','estimable','directional','gap']].to_string(index=False),flush=True)
    # Small design checks. Fixed panel size sweep, no outcome filtering.
    rows=[]
    for n,p,maximum in [(3,2,5),(4,2,8),(5,3,8),(4,3,5),(6,4,8)]:
        for sym in (True,False):
            table=[]
            A=vandermonde(n,p)
            for d in range(1,maximum+1 if sym else min(maximum,5)+1):
                z=dimension(A,d,sym)
                rows.append(dict(n=n,p=p,symmetric=sym,**z))
                table.append(z['estimable'])
            print(n,p,sym,table,flush=True)
    pd.DataFrame(rows).to_csv(out/'ranks.csv',index=False)
    # Independent check via exact expectation of a family of cubes.
    a,b,u,v,w=sy.symbols('a b u v w')
    samples=[]
    for i,j,k in product((-1,1),repeat=3):
        X=a+u*i;Y=b+v*j;Z=a+b+w*k
        L,R=X,Z-Y
        samples.append([2*((L+R)/2)**3-(L**3+R**3)/2,X*Y*Z])
    assert sy.simplify(sum(s[0]for s in samples)/8-a**3)==0
    assert sy.simplify(sum(s[1]for s in samples)/8-a*b*(a+b))==0
if __name__=='__main__':run()
