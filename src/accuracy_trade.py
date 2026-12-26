"""S373. Identical pair margins and simultaneous predictability limits.

For the equal-weight pair target, a strict improvement on the shuffle
holding EVERY two-coordinate marginal fixed is possible in binary counts
a>=b exactly when a>=4,b>=3. Necessity: if b<=2 the minority positions
already specify the law. At 3:3 a path has 1-indicators on three positions.
Sum its mass with that of its complement. Expanding the complementary
indicator product cancels the cubic, so this sum is fixed by two-way
margins. Averaging a law and its complement therefore gives exactly the
uniform law. The objective is complement-invariant and concave, hence
the uniform law is optimal. Sufficiency at 4:3: use positions (1,6),
(2,7),(3,4) in seven_trade with sign + and double the original mass units.
The exact improvement is 49727/1022105 on base 72/25.

Use a uniform prefix and inspect the last seven slots. If exactly the
chosen inventory remains use that new law, otherwise the ordinary
shuffle. Every pair of positions is unchanged in distribution, including
pairs involving prefix slots, by conditioning. Every earlier prospective
reward is unchanged, because an earlier window either misses the suffix
or uses only its first letter, which has its original marginal at every
reached boundary history. The gain is multiplied by exactly the positive
hypergeometric probability of this suffix inventory. This is a universal
rule independent of total length. At a fixed interior proportion the
probability tends to a positive constant. One can also apply the rule in
the complementary case, but the claims use one orientation.

With the additional requirement that the expected total number of
correct Bayes guesses not increase, the exact condition is a>=5,b>=3.
In fact a strict decrease in correct guesses is then possible. The same
suffix argument applies using the eight-position 5:3 certificate below.
For impossibility at 4:3 and 4:4, take the pair gradient g at uniform
path masses. For each prefix with tied guess choose a randomized guess
on these tied symbols. If g on each path equals a polynomial in at most
two positions plus lambda >=0 times its expected number of matches to
these guesses (untied guesses always optimal at uniform), then by
concavity, the moment constraints, and optimality of the best guess
under an alternative,
       J(X)-J(U) <= lambda * [G_guess(X)-G_guess(U)].
Below we obtain and verify such rational identities, path by path.
This is not the quadratic criterion. At fixed two-way margins every
strict pair improvement loses one-step Gini by S371. No implication for
an actual participant's guesses, effect magnitude or response bias.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb,gcd
from collections import defaultdict
from functools import reduce
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.linalg import qr
import clarabel
import pandas as pd
from pair_constraints import matrix,transitions,paths,masses,diagnostics
from seven_trade import words,summary,margins,multiplier
from measure_source import ROOT,BASE

def derivative(w):
    # Gradient per path at a positive uniform shuffle, in rational arithmetic.
    g=[F(0)for x in w];n=len(w[0])
    for j in range(n-1):
        mass=defaultdict(lambda:[0]*4)
        for x in w:mass[x[:j]][2*x[j]+x[j+1]]+=1
        for i,x in enumerate(w):
            v=mass[x[:j]]
            if min(v)>0:
                h=16/sum(F(1,z)for z in v)
                g[i]+=(h/(4*v[2*x[j]+x[j+1]]))**2
    return g
def tangent(w,collapse):
    n=len(w[0]);k=sum(w[0]);g=derivative(w)
    # use the unweighted pair indicators alone for this fixed nontrivial k.
    def selected(x,j):
        a=k-sum(x[:j]);b=n-j-a
        return (int(a>b),None if a!=b else(j if collapse else x[:j]))
    ties=sorted({selected(x,j)[1]for x in w for j in range(n)if selected(x,j)[1]!=None})
    rows=[]
    for x in w:
        q=[selected(x,j)for j in range(n)]
        y=[int(x[i] and x[j])for i,j in combinations(range(n),2)]
        h=sum(int(x[j]==q[j][0])for j in range(n))
        t=[sum(2*x[j]-1 for j in range(n)if q[j][1]==key)for key in ties]
        rows.append(y+[h]+t)
    A=np.array(rows);d=comb(n,2);m=len(ties)
    C=np.column_stack([np.zeros((m,d)),-np.ones(m),np.eye(m)])
    c=np.zeros(A.shape[1]);c[d]=1.
    u=linprog(c,A_ub=C,b_ub=np.zeros(m),A_eq=A,b_eq=np.array(g,float),
       bounds=[(None,None)]*d+[(0.,None)]*(m+1),method='highs')
    if not u.success:return None
    y=[F(float(x)).limit_denominator(10**7)for x in u.x]
    assert y[d]>=0 and all(0<=a<=y[d]for a in y[d+1:])
    for a,h in zip(rows,g):assert sum(q*b for q,b in zip(a,y))==h
    return y[d],y[:d],list(zip(ties,y[d+1:]))
def cone(counts):
    # Maximize common *fractional* improvement H/H0-1 and 1-G/G0.
    # Dualize the minimum by alpha H0 + beta G0 = 1. Independently
    # evaluate the real law and normalized dual below, without trusting
    # solver termination. Marginal equations are independent QR rows.
    a=paths(counts);k=2;A=matrix(a,k,'allpairs')
    r,n=A.shape;u=np.ones(n)/n;b=A@u
    M=masses(a,k,2);T=transitions(a,k)
    H=summary(words(sum(counts),counts[1]),[1]*n)
    h0=float(H['info']);g0=float(H['guess'])
    p=M.shape[0];q=T.shape[0]
    D=r+2+2*p+q
    I=sp.eye(D,format='csr');Y=I[:r];alpha=I[r];beta=I[r+1]
    U=I[r+2:r+2+p];Z=I[r+2+p:r+2+2*p];W=I[r+2+2*p:]
    sm=lambda m,j:sp.kron(sp.eye(m//j),np.ones((1,j)),format='csr')
    rep=lambda m:sp.csr_matrix(np.ones((m,1)))
    V=lambda R,c:sp.kron(R,np.array(c)[:,None],format='csr')
    E=sp.vstack([h0*alpha+g0*beta,sm(p,4)@Z/4-rep(p//4)@alpha,sm(q,2)@W-rep(q//2)@beta])
    S=sp.vstack([-sp.csr_matrix(A.T)@Y+M.T@U-T.T@W,-W])
    R=V(U,[-1,-1,0])+V(rep(p)@alpha,[-1,1,0])+V(Z,[0,0,-2])
    cones=[clarabel.ZeroConeT(E.shape[0]),clarabel.NonnegativeConeT(S.shape[0])]+[
        clarabel.SecondOrderConeT(3)for _ in range(p)]
    c=np.r_[b,-h0,g0,np.zeros(D-r-2)]
    dc=np.zeros(E.shape[0]+S.shape[0]+R.shape[0]);dc[0]=1.
    opt=clarabel.DefaultSettings();opt.verbose=False;opt.max_threads=1;opt.max_iter=300
    opt.tol_feas=opt.tol_gap_abs=opt.tol_gap_rel=1.e-10
    s=clarabel.DefaultSolver(sp.csc_matrix((D,D)),c,sp.vstack([E,S,R],format='csc'),dc,cones,opt).solve()
    v=np.array(s.x);l=max(0.,v[r]);m=max(0.,v[r+1]);scale=h0*l+g0*m
    l/=scale;m/=scale
    z=(Z@v).reshape(-1,4);z/=z.mean(1,keepdims=True)
    w=np.maximum(0,(W@v).reshape(-1,2));w/=w.sum(1,keepdims=True)
    price=v[:r]
    upper=b@price+(l*M.T@(z*z).ravel()-m*T.T@w.ravel()-A.T@price).max()-l*h0+m*g0
    x=np.array(s.z[E.shape[0]:E.shape[0]+n])
    x+=A.T@np.linalg.solve(A@A.T,b-A@x)
    mix=max(0.,(-x/u).max());x=(x+mix*u)/(1+mix);x=np.maximum(x,0.)
    base=diagnostics(a,2,u);row=diagnostics(a,2,x)
    gt=1-row['guess']/base['guess'];ht=row['pair']/h0-1
    assert row['allpairs']<1.e-8 and -1.e-7<upper-min(gt,ht)<1.e-6
    return dict(counts='-'.join(map(str,counts)),upper=upper,relative=min(gt,ht),guess_gain=gt,info_gain=ht,
        base_pair=h0,base_guess=base['guess'],**row),x
def integer(w,x,den=10**6):
    # Mix halfway back to uniform for strict positivity. Fix each equality
    # exactly by rounding the free coordinates of a rational nullspace.
    from flint import fmpq_mat
    n=len(w[0]);m=len(w)
    A=fmpq_mat([[a[i]*a[j]for a in w]for i,j in combinations(range(n),2)])
    R,r=A.rref()
    pivots=[next(j for j in range(m)if R[i,j])for i in range(r)]
    free=[j for j in range(m)if j not in pivots]
    u=[F(int(round(y*den*m)),den)for y in x]
    for i,j in enumerate(pivots):
        u[j]=1-sum(F(str(R[i,k]))*(u[k]-1)for k in free)
    D=reduce(lambda a,b:a*b//gcd(a,b),[v.denominator for v in u])
    v=[D+int(D*y)for y in u]
    a=reduce(gcd,v)
    v=[q//a for q in v]
    assert min(v)>0 and sum(v)%m==0 and margins(w,v)==margins(w,[sum(v)//m]*m)
    return v

# A small integer witness. A search over signed path perturbations with
# fixed pair counts, positive pair derivative and negative one-sided
# guessing derivative found these two sets. Exact verification below is
# independent of how they were found. The table is not a claim of
# minimality. Every weight is 7,8 or 9 out of 448 tickets. By concavity
# of information and convexity of guesses any positive mixture with
# the uniform law works as well.
PLUS={'126','134','236','245','247','248','456','578'}
MINUS={'124','136','234','246','256','278','457','458'}
def tickets(x):
    key=''.join(str(j+1)for j,y in enumerate(x)if y)
    return 8+int(key in PLUS)-int(key in MINUS)
def certificate(d):
    w=words(d,3)
    pairs=((0,5),(1,6),(2,3))
    if d==7:v=[multiplier(x,pairs,1)for x in w]
    elif d==8:v=[tickets(x)for x in w]
    else:raise ValueError('suffix')
    b=[sum(v)//len(v)]*len(v)
    assert sum(v)==sum(b) and min(v)>0 and margins(w,v)==margins(w,b)
    new=summary(w,v);old=summary(w,b)
    ret={k:new[k]-old[k]for k in old}
    assert ret['info']>0 and ret['gini']<0
    if d==7:assert ret['info']==F(49727,1022105)
    if d==8:assert ret['guess']==-F(1,448)
    return ret
def suffix_law(a,b,d):
    # Fixed orientation for the chosen minority symbol 1.
    if b<3 or a<d-3:raise ValueError('suffix inventory unavailable')
    w=words(a+b,b)
    def weight(x):
        y=x[-d:]
        if d==7:return multiplier(y,((0,5),(1,6),(2,3)),1)if sum(y)==3 else 2
        if d==8:return tickets(y)if sum(y)==3 else 8
        raise ValueError('suffix')
    return w,[weight(x)for x in w]
def suffix_checks():
    for d in (7,8):
        r=certificate(d)
        for a,b in [(d-3,3),(6,3),(5,4),(5,5),(8,4),(9,5)]:
            w,v=suffix_law(a,b,d);u=[sum(v)//len(v)]*len(v)
            assert min(v)>0 and margins(w,v)==margins(w,u)
            prob=F(comb(a,d-3)*comb(b,3),comb(a+b,d))
            base=summary(w,u);new=summary(w,v)
            for j in r:assert new[j]-base[j]==prob*r[j]
            yield dict(a=a,b=b,d=d,trigger=str(prob),tickets=sum(v),info_diff=str(prob*r['info']),
               info_gain=float(prob*r['info']),guess_change=str(prob*r['guess']),
               gini_change=str(prob*r['gini']),full_change=str(prob*r['full']))
def proofs():
    for a,b in [(4,3),(4,4)]:
        w=words(a+b,b)
        t=tangent(w,False)
        assert t is not None
        lam,y,table=t
        assert lam==F(12,5)
        # Entries in table are lambda times the probability of guess 1
        # on that tie. Prefix and pair indices are distinct objects.
        for (i,j),r in zip(combinations(range(a+b),2),y):
            yield dict(a=a,b=b,price=str(lam),type='pair',key=f'{i+1}-{j+1}',value=str(r))
        for h,r in table:
            yield dict(a=a,b=b,price=str(lam),type='tie_probability',
                       key='p'+''.join(map(str,h)),value=str(r/lam))
def run():
    out=ROOT/'results/S373';out.mkdir(exist_ok=True)
    p=pd.DataFrame(proofs());p.to_csv(out/'obstruction.csv',index=False)
    t=pd.DataFrame(suffix_checks());t.to_csv(out/'suffix.csv',index=False)
    print(t[['a','b','d','trigger','info_gain','guess_change','full_change']].to_string(index=False))
    rows=[];s={}
    for counts in [(5,3),(6,3),(5,4),(5,5),(8,4)]:
        r,x=cone(counts)
        s[r['counts']]=x
        rows.append(r)
    d=BASE/'s373laws';d.mkdir(exist_ok=True)
    np.savez_compressed(d/'simultaneous.npz',**s)
    h=pd.DataFrame(rows)
    h.to_csv(out/'simultaneous.csv',index=False)
    print(h[['counts','relative','upper','base_pair','pair','base_guess','guess','gini']].to_string(index=False))
if __name__=='__main__':run()
