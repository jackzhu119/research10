"""S323. Independent dot expansion, exact noise-order contraction and checks."""
from functools import lru_cache
from itertools import combinations
from collections import Counter
from pathlib import Path
from math import comb
import sys
import numpy as np
import pandas as pd
import event_inverse as inverse
from crossed_balance import balanced,balanced_estimate
from design_area import contexts,prepare,evaluate
from uniform_area import area

ROOT=Path(__file__).resolve().parents[1]
def minors(u,v):
    m=np.outer(u,v)-np.outer(v,u)
    i,j=np.nonzero(np.triu(m,1))
    return [(a,b,m[a,b])for a,b in zip(i,j)]
def expand(rows,labels):
    out=Counter()
    for first,second,weight in rows:
        for i,j,u in first:
            for k,l,v in second:
                assert len({i,j,k,l})==4
                out[inverse.quad(i,k,j,l)]+=weight*u*v
                out[inverse.quad(i,l,j,k)]-=weight*u*v
    return np.array([out[tuple(v)]for v in labels])
def route_terms(routes):
    for a,b,weight in zip(*routes):
        yield minors(*a),minors(*b),weight
def leave_terms(fits):
    for a,b,ix,L,B in fits:
        M=np.zeros((len(L),len(ix)+2))
        M[:,ix]=L
        s,t=np.triu_indices(len(L),1)
        # sum_i<j B_ij (L_i outer L_j - L_j outer L_i)
        X=M[s].T@(B[:,None]*M[t])
        D=X-X.T
        i,j=np.nonzero(np.triu(D,1))
        yield [(a,b,1.)],[(g,h,D[g,h])for g,h in zip(i,j)],1.
def ordinary(n,s):
    a,b=inverse.system(n,s)
    A,C=contexts(b[:n],b[n:])
    return prepare(A,C/np.sqrt(n))
def bank(n,s,exact=False):
    labels,w,_,_=inverse.solve(n,s,True,exact)
    alt,v,_,_=inverse.solve(n,s,False,exact)
    assert np.array_equal(alt,labels)
    return labels,dict(invariant=w,unrestricted=v,
            balanced=expand(route_terms(balanced(s,n//s,2)),labels),
            leave=expand(leave_terms(ordinary(n,s)),labels))
def by_order(labels,w,Y,V):
    """Exact variance by number of error rows, V[i] is diagonal of row covariance."""
    n,d=Y.shape
    if V.shape!=Y.shape or (V<0).any():raise ValueError('variance')
    K=np.zeros((n,)*4)
    i,j,k,l=labels.T
    for a,b,c,e in [(i,j,k,l),(k,l,i,j)]:
        K[a,b,c,e]=K[b,a,c,e]=K[a,b,e,c]=K[b,a,e,c]=w
    G=Y@Y.T
    # r=1,2
    H=.5*(K.reshape(n*n,n*n)@G.ravel()).reshape(n,n)
    L=H@Y
    r1=np.sum(L*L*V)
    p,q=np.triu_indices(n,1)
    M=H[p,q,None,None]*np.eye(d)+Y.T@K[p,:,q,:]@Y
    r2=(M*M*V[p,:,None]*V[q,None,:]).sum()
    # r=3
    a,b,c=np.array(list(combinations(range(n),3))).T
    x=K[a,b,c]@Y;y=K[a,c,b]@Y;z=K[b,c,a]@Y
    E=np.eye(d)
    T=x[:,None,None,:]*E[None,:,:,None]+y[:,None,:,None]*E[None,:,None,:]+z[:,:,None,None]*E[None,None,:,:]
    r3=(T*T*V[a,:,None,None]*V[b,None,:,None]*V[c,None,None,:]).sum()
    # r=4. The coefficient sums on each support vanish. Terms with all four
    # feature slots equal cancel, leaving only different indices on each pair.
    assert np.max(abs(w+K[i,k,j,l]+K[i,l,j,k]))<1.e-10
    u=V[i]*V[j];v=V[k]*V[l]
    r4=w**2@(u.sum(1)*v.sum(1)-(u*v).sum(1))
    return np.array([r1,r2,r3,r4])
def calibration(dst):
    """The rational stationarity equations are checked against every row."""
    details=[];exact=[]
    rng=np.random.default_rng(1226323)
    for n,s in [(4,0),(5,0),(6,0),(8,0),(9,3)]:
        for invariant in [True,False]:
            a,w,t,r=inverse.solve(n,s,invariant,True)
            item,batch=inverse.system(n,s)
            Z=rng.normal(size=(n,4));shift=rng.normal(size=(max(batch)+1,4))
            M=np.cov(Z.T,bias=True)
            y=(M.trace()**2-(M**2).sum())/2
            pred=inverse.evaluate(Z[item]+shift[batch],a,w)
            np.testing.assert_allclose(y,pred,atol=1.e-11)
            z=rng.normal(size=(2*n,4))
            f=inverse.evaluate(z,a,w)
            g=inverse.evaluate(z+shift[batch],a,w)
            if not s and invariant:
                np.testing.assert_allclose(f,area(z[:n],z[n:]),atol=1.e-12)
            if invariant:np.testing.assert_allclose(f,g,atol=1.e-11)
            details.append(dict(items=n,grid_rows=s,invariant=invariant,clean_error=abs(y-pred),shift_change=abs(f-g),**t))
            which,m=inverse.orbits(n,s)
            first={}
            for key,h in which.items():first.setdefault(h,key)
            for h,v in enumerate(r):
                exact.append(dict(items=n,grid_rows=s,invariant=invariant,orbit=h,multiplicity=m[h],
                   i=first[h][0],j=first[h][1],k=first[h][2],l=first[h][3],coefficient_times_n_cubed=v))
    pd.DataFrame(details).to_csv(dst/'certificates.csv',index=False)
    pd.DataFrame(exact).to_csv(dst/'rational.csv',index=False)
def trials(dst):
    labels,weights=bank(9,3,True)
    item,b=inverse.system(9,3)
    rng=np.random.default_rng(323406)
    Y=rng.normal(size=(4,18,4))
    for key,ref in [('balanced',balanced_estimate(Y,balanced(3,3,2))),('leave',evaluate(ordinary(9,3),Y))]:
        np.testing.assert_allclose(ref,inverse.evaluate(Y,labels,weights[key]),atol=1.e-11)
    nu=rng.normal(size=(6,4))[b]
    z=rng.normal(size=(9,4))[item]
    allq=[];stress=[]
    for noise in ['identity','spectrum','batch','mixed']:
        V=np.ones_like(z)
        if noise=='spectrum':V*=np.array([2,.45,1,.15])
        if noise=='batch':V*=np.array([.05,.05,.05,2.,2.,2.])[b,None]
        if noise=='mixed':V*=rng.lognormal(0,1.5,size=z.shape)
        for signal in (0.,.25,1.,4.):
            for scale in (0.,1.,10.):
                mu=signal*z+scale*nu
                for key,w in weights.items():
                    r=by_order(labels,w,mu,V)
                    allq.append(dict(noise=noise,signal=signal,scale=scale,method=key,
                        variance=r.sum(),linear=r[0],second=r[1],third=r[2],fourth=r[3]))
    v=pd.DataFrame(allq)
    for key in ('balanced','invariant'):
        h=v[v.method==key].pivot(index=['noise','signal'],columns='scale',values='variance')
        np.testing.assert_allclose(h[0.],h[10.],rtol=1.e-10)
    v.to_csv(dst/'variance.csv',index=False)
    print(v.query('noise=="identity" and scale==0').pivot(index='signal',columns='method',values='variance').round(6))
    # For a support bearing a larger norm than an alternative, turn on
    # errors only on those four events. A legitimate heterogeneity diagnostic.
    for key in ['invariant','unrestricted']:
        for alt in ['balanced','leave']:
            h=Counter()
            for a,u,t in zip(labels,weights[key],weights[alt]):
                h[tuple(sorted(a))]+=u*u-t*t
            support=max(h,key=h.get)
            V=np.zeros_like(z);V[list(support)]=1.
            r,t=[by_order(labels,weights[x],np.zeros_like(z),V).sum()for x in (key,alt)]
            stress.append(dict(proposed=key,alternative=alt,events='-'.join(map(str,support)),
                             proposed_variance=r,alternative_variance=t,excess=r-t))
    pd.DataFrame(stress).to_csv(dst/'heterogeneity.csv',index=False)
    # Separate stochastic check of all four orders together.
    sim=[]
    Q={k:inverse.quadratic(labels,w)for k,w in weights.items()}
    for mode in ('gaussian','skew'):
        mu=z*.45+nu
        V=rng.uniform(.25,1.7,size=z.shape)
        truth=inverse.evaluate(mu,labels,weights['invariant'])
        draws=[]
        for h in range(96):
            f=rng.normal(size=(512,*z.shape)) if mode=='gaussian'else rng.exponential(size=(512,*z.shape))-1
            U=mu+f*np.sqrt(V)
            draws.append(np.stack([inverse.batch(U,q)for q in Q.values()]))
        draws=np.concatenate(draws,axis=1)
        for (k,w),a in zip(weights.items(),draws):
            r=by_order(labels,w,mu,V)
            se=np.sqrt(r.sum()/len(a))
            sim.append(dict(method=k,noise=mode,n=len(a),target=truth,average=a.mean(),error_se=(a.mean()-truth)/se,
                            variance=r.sum(),observed=a.var(ddof=1),ratio=a.var(ddof=1)/r.sum()))
    t=pd.DataFrame(sim);t.to_csv(dst/'check.csv',index=False)
    print(t[['noise','method','error_se','ratio']].round(4).to_string(index=False))
if __name__=='__main__':
    dst=ROOT/'results/S323';dst.mkdir(exist_ok=True)
    calibration(dst);trials(dst)

