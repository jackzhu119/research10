"""S367. Preserve experimental margins while optimizing pair precision.

Every design is a probability measure over all paths with the required
inventory. Preserve positions, adjacent pairs, or every pair of positions
by matching their linear moments under a fresh shuffle. Never conflate
these with prefix-conditional laws. In the binary case preserving all
moments through degree t is exactly a weighted t-design on subsets of
the minority size k. At t=k the entire path law is fixed by the event
that all k minority letters are at those specified positions. In
particular a 6:3 design can only change third-order and higher structure
if every pair margin is preserved. For all alphabets and length L, if
the unconditional averaged L-word distribution remains the shuffle's,
Jensen bounds the total H by the number of starts times H of that word
distribution. At fixed interior proportions it differs by O(log n)
at most from the original shuffle, by S364. No linear gain is possible
under this extra restriction.

Also solve independent caps at the shuffle values: expected number of
correct guesses <=G, or total single-assignment harmonic information >=I.
For x the vector of path masses the first cost is sum_h max_i (Tx)_hi.
The second is sum_h f((Nx)_h). Prefixes without all required letters
are kept for guessing but can be omitted from the information map.

Extend assignment_cones.program by a Lagrange multiplier. Guessing
adds alpha G to the upper objective and subtracts T'eta from the
path payoffs, with eta>=0 summing to alpha at each prefix. Precision
subtracts beta I and adds beta N'z^2 with unit mean z per prefix.
Use perspective variables b=beta z, v >= b^2/beta via Lorentz cones.
For either bound, verify a proposed dual directly after renormalization:
an upper bound is the highest path payoff plus the term in G or I.
For the constrained primal use a strictly feasible path law to repair
any residual near the cap. Floating-point checks, not integer certificates.
"""
from functools import lru_cache
from collections import defaultdict
from itertools import combinations
import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr
from scipy.optimize import linprog
import pandas as pd
import clarabel
from assignment_cones import masses,program
from overlap_capacity import reward
from measure_source import BASE,ROOT
from pair_baselines import path_set
COUNTS=[(6,3),(4,4),(5,5),(8,2),(8,4),(3,2,2)]
def words_exact(x):
    if not sum(x):yield ();return
    for i,h in enumerate(x):
        if h:
            for q in words_exact(x[:i]+(h-1,)+x[i+1:]):yield (i,)+q
def paths(x):
    return path_set(sum(x),x[1])if len(x)==2 else np.array(list(words_exact(x)),int)
def matrix(a,k,mode):
    n,t=a.shape
    if mode=='free':return np.ones((1,n))
    pre=np.eye(k)[a].transpose(1,2,0)[:,:-1,:]
    items=[np.ones((1,n)),pre.reshape(-1,n)]
    if mode in ['adjacent','allpairs']:
        for i,j in combinations(range(t),2):
            if j==i+1 or mode=='allpairs':
                items.append((pre[i,:,None,:]*pre[j,None,:,:]).reshape(-1,n))
    b=np.vstack(items)
    _,r,o=qr(b.T,mode='economic',pivoting=True)
    A=b[o[:sum(abs(r.diagonal())>1.e-9)]]
    assert np.max(abs(A.T@np.linalg.lstsq(A.T,b.T,rcond=None)[0]-b.T))<1.e-8
    return A
def transitions(a,k):
    d={};rows=[];cols=[]
    for i,p in enumerate(a):
        for j,y in enumerate(p):
            key=tuple(p[:j]);index=d.setdefault(key,len(d))
            rows.append(index*k+y);cols.append(i)
    return sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(k*len(d),len(a)))
def evaluate(a,k,x,L):
    # Direct recomputation from literal paths, no sparse solver matrix.
    prefixes=defaultdict(lambda:np.zeros(k**L))
    for y,p in zip(x,a):
        for j in range(len(p)-L+1):
            h=0
            for z in p[j:j+L]:h=k*h+z
            prefixes[tuple(p[:j])][h]+=y
    q=np.stack(list(prefixes.values()))
    h=q.sum(1);t=h>0
    assert abs(h.sum()-(a.shape[1]-L+1))<1.e-8
    f=reward(q)
    return dict(score=f.sum(),coverage=h[(q>1.e-12).all(1)].sum()/h.sum(),
      guess=q.max(1).sum(),gini=k**L/(k**L-1)*(h.sum()-np.sum(q[t]**2/h[t,None])))
def diagnostics(a,k,x):
    j=evaluate(a,k,x,1);h=evaluate(a,k,x,2)
    z=np.eye(k)[a].reshape(len(a),-1)
    u=x-1./len(x);diff=(z.T*u)@z
    parts=diff.reshape(a.shape[1],k,a.shape[1],k)
    xp=x[x>0]
    return dict(pair=h['score'],single=j['score'],gini=j['gini'],guess=j['guess']/a.shape[1],
           full_mass=h['coverage'],position=np.max(abs(u@z)),adjacent=max(abs(parts[i,:,i+1,:]).max()
           for i in range(a.shape[1]-1)),allpairs=np.max(abs(diff)),entropy=-(xp@np.log2(xp)),
           min_mass=x.min(),max_mass=x.max())
def cap_program(M,k,Q,mode):
    r,n=M.shape;s=Q.shape[0];V=k*k
    assert r%V==s%k==0 and mode in ['guess','single']
    x0=np.full(n,1/n);guess=mode=='guess'
    f=lambda x:(Q@x).reshape(-1,k)
    cost=(lambda x:f(x).max(1).sum())if guess else(lambda x:-reward(f(x)).sum())
    cap=cost(x0)
    out=2+2*r+s*(1 if guess else 2)
    mat=sp.eye(out,format='csr')
    y=mat[0];la=mat[1];U=mat[2:2+r];Z=mat[2+r:2+2*r]
    B=mat[2+2*r:2+2*r+s]
    rep=lambda m:sp.csr_matrix(np.ones((m,1)))
    sm=lambda m,q:sp.kron(sp.eye(m//q),np.ones((1,q)),format='csr')
    unit=lambda m:np.ones(m)
    con=[sm(r,V)@Z/V];rhs=[unit(r//V)]
    if guess:con.append(sm(s,k)@B-rep(s//k)@la)
    else:con.append(sm(s,k)@B/k-rep(s//k)@la)
    rhs.append(np.zeros(s//k));d=r//V+s//k
    con.append(-rep(n)@y+M.T@U)
    rhs.append(np.zeros(n))
    if guess:
        con[-1]=con[-1]-Q.T@B
        con.append(-B);rhs.append(np.zeros(s))
    else:
        J=mat[2+2*r+s:]
        con[-1]=con[-1]+Q.T@J
    cones=[clarabel.ZeroConeT(d),clarabel.NonnegativeConeT(n+(s if guess else 0))]
    def vector(H,c):
        return sp.kron(H,[[c[0]],[c[1]],[c[2]]],format='csr')
    con.append(vector(U,[-1,-1,0])+vector(Z,[0,0,-2]))
    rhs.append(np.tile([1.,-1.,0.],r))
    cones+=[clarabel.SecondOrderConeT(3)for _ in range(r)]
    if not guess:
        con.append(vector(J,[-1,-1,0])+vector(B,[0,0,-2])+vector(rep(s)@la,[-1,1,0]))
        rhs.append(np.zeros(s*3))
        cones+=[clarabel.SecondOrderConeT(3)for _ in range(s)]
    opts=clarabel.DefaultSettings();opts.verbose=False;opts.max_threads=1;opts.max_iter=200
    opts.tol_feas=opts.tol_gap_abs=opts.tol_gap_rel=2.e-10
    obj=np.r_[1.,cap,np.zeros(out-2)]
    solver=clarabel.DefaultSolver(sp.csc_matrix((out,)*2),obj,sp.vstack(con,format='csc'),
                                  np.concatenate(rhs),cones,opts)
    sol=solver.solve()
    if str(sol.status)not in ('Solved','AlmostSolved','InsufficientProgress'):raise ArithmeticError(str(sol.status))
    v=np.asarray(sol.x)
    L=max(0.,v[1]);z=(Z@v).reshape(-1,V);z/=z.mean(1,keepdims=True)
    pay=M.T@(z*z).ravel()
    if L>1.e-11:
        b=(B@v).reshape(-1,k)
        if guess:
            b=np.maximum(b,0.)
            assert np.all(b.sum(1)>0)
            pay-=Q.T@(L*b/b.sum(1,keepdims=True)).ravel()
        else:
            b/=b.mean(1,keepdims=True)
            pay+=Q.T@(L*b**2).ravel()
    else:L=0.
    upper=pay.max()+L*cap
    x=np.asarray(sol.z[d:d+n]);x=np.maximum(x,0);x/=x.sum()
    mix=0.
    if cost(x)>cap:
        if guess:
            r2=linprog(np.r_[np.zeros(n),unit(s//k)],A_ub=sp.hstack([Q,-sm(s,k).T]),
                      b_ub=np.zeros(s),A_eq=np.r_[unit(n),np.zeros(s//k)][None],b_eq=[1.],
                      bounds=(0,None),method='highs')
            assert r2.success
            anchor=r2.x[:n]
        else:
            _,anchor=program(np.ones((1,n)),np.ones(1),Q,np.ones(k)/k,x0)
        margin=cap-cost(anchor)
        if margin>1.e-9:
            mix=min(1.,(cost(x)-cap+1.e-12)/(cost(x)-cap+margin))
            x=(1-mix)*x+mix*anchor
    score=reward((M@x).reshape(-1,V)).sum()
    assert score<=upper+1.e-7 and cost(x)<=cap+1.e-8 and upper-score<1.e-4,(score,upper,cost(x),cap)
    return dict(primal=score,upper=upper,slack=upper-score,residual=max(0.,cost(x)-cap),
                mix=mix,status=str(sol.status)),x
def solve(counts,cap=True):
    a=paths(counts);k=len(counts)
    n=len(a);u=np.full(n,1./n)
    M=masses(a,k,2);W=np.full(k*k,1/(k*k));N=masses(a,k,1);T=transitions(a,k)
    tag='-'.join(map(str,counts))
    base=diagnostics(a,k,u)
    yield dict(counts=tag,n=n,mode='shuffle',gain=0.,**base),u
    for mode in ['free','position','adjacent','allpairs']+(['guess','single']if cap else []):
        if mode in ('single','guess'):
            s,x=cap_program(M,k,T if mode=='guess'else N,mode)
            r=1
        else:
            A=matrix(a,k,mode);r=len(A)
            s,x=program(A,A@u,M,W,u)
        v=diagnostics(a,k,x)
        assert abs(s['primal']-v['pair'])<1.e-8 and v['pair']>=base['pair']-1.e-6 and s['slack']<1.e-4
        if mode in ('position','adjacent','allpairs'):assert v[mode]<1.e-7
        if mode=='guess':assert v['guess']<=base['guess']+1.e-8
        if mode=='single':assert v['single']>=base['single']-1.e-8
        yield dict(counts=tag,n=n,mode=mode,rank=r,gain=v['pair']-base['pair'],
              upper=s['upper'],slack=s['slack'],residual=s['residual'],**v),x
def run():
    out=ROOT/'results/S367';out.mkdir(exist_ok=True)
    d=BASE/'s367laws';d.mkdir(exist_ok=True)
    rows=[]
    for counts in COUNTS:
        t=list(solve(counts))
        a=pd.DataFrame([x for x,y in t]);rows.append(a)
        np.savez_compressed(d/('law-'+t[0][0]['counts']+'.npz'),paths=paths(counts),
           **{x['mode']:y for x,y in t})
        print(counts,'max slack',a.slack.max(),flush=True)
        if counts==(6,3):print(a[['mode','pair','gain','single','guess','position','adjacent',
                                 'allpairs','full_mass','entropy']].round(5).to_string(index=False),flush=True)
    t=pd.concat(rows,ignore_index=True);t.to_csv(out/'margin.csv',index=False)
    print(t.pivot(index='counts',columns='mode',values='gain').round(6).to_string())
if __name__=='__main__':run()
