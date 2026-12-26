"""S320. Competitive robustness and frequency ablations without known targets."""
from pathlib import Path
from itertools import permutations
import numpy as np
import scipy.linalg as la
import pandas as pd
from scipy.special import logsumexp,softmax
from sklearn.covariance import oas
import sys
from share_fit import splits,inputs,second,sign_all,predict,product_mean
from single_display import design,CORE
from single_response import prior,signal
from orient_fit import sample,predictability
from orientation import Lmat

CODES=np.array(list(permutations(range(5))))
def prepare(rows,balanced):
    q=[];U=[];h=[];R=[];v=[];cells=[]
    L=Lmat(5);words=np.eye(5)[CODES].reshape(120,25)
    for r in rows.values():
        c=inputs(r)
        if balanced:
            cells.append([a[:3]for a in c])
            c=[a[[0,-1]]for a in c]
            z=np.stack([x.mean(0)for x in c])
            # Each physical type occurs exactly twice. Residualize in cell space.
            W=words@L
            Z=2*W@z;g=2*np.sum(W**2,1)
            assert np.allclose(g,8.)
            v.append(np.zeros(z.shape[1]))
        else:
            cells.append(c)
            codes,_,M,V=design(r['letters'])
            np.testing.assert_array_equal(codes,CODES)
            X=M@signal(r['post'])
            Z=V.T@X;g=np.sum(V**2,0)
            freq=np.stack([np.bincount(x,minlength=5)for x in r['letters']])
            ok=(freq[np.arange(5),codes]==8).all(1)
            if not ok.any():raise ValueError('no count-derived assignment')
            v.append(Z[ok].mean(0))
        q.append(second(c));U.append(Z);h.append(g)
        R.append(np.vstack([x-x.mean(0)for x in c]))
    return [np.stack(x)for x in [q,R,U,h,v]],cells
def median(B,maxiter=500):
    """Geometric median in ordinary matrix Frobenius distance."""
    n=len(B)
    X=B.reshape(n,-1);D=X@X.T
    w=np.ones(n)/n
    for i in range(maxiter):
        t=D@w
        v=np.maximum(0,D.diagonal()+w@t-2*t)
        if np.min(v)<=np.finfo(float).eps*max(1.,v.max()):
            # Exact data atom: check the subgradient before declaring convergence.
            j=v.argmin();f=X-X[j];m=np.linalg.norm(f,axis=1)
            A=m>0
            if np.linalg.norm((f[A]/m[A,None]).sum(0))<=(~A).sum():return B[j]
        u=np.divide(1,np.sqrt(v),where=v>0,out=np.zeros_like(v))
        u/=u.sum()
        if np.linalg.norm(w-u)<1e-10:return (u@X).reshape(B.shape[1:])
        w=u
    raise ArithmeticError('geometric median did not converge')
def lead(A):return la.eigh(.5*(A+A.T),subset_by_index=[len(A)-1,len(A)-1])[1][:,0]
def whiten(R):
    C,_=oas(np.vstack(R),assume_centered=True)
    return la.solve_triangular(la.cholesky(C,lower=True),np.eye(len(C)),lower=True),C
def em(U,g,start,maxiter=200):
    """Gaussian model. One common displacement in whitened response space.

    Conditional on assignment h for each record, drop the constant from
     -||X_i - v_ih w'||_F^2/2
    giving logits U_ih.w - ||v_ih||^2||w||^2/2. The denominator in
    the exact M step is the sum of posterior expected assignment energies.
    """
    n,k,p=U.shape
    X=U.reshape(-1,p)
    def fit(a):
        old=-np.inf;z=a.copy()
        for it in range(maxiter+1):
            q=(X@z).reshape(n,k)-.5*(z@z)*g
            f=float((logsumexp(q,axis=1)-np.log(k)).mean())
            if f<old-1e-7*(1+abs(f)):raise ArithmeticError('likelihood decrease')
            converged=f-old<=1e-10*(1+abs(f))
            if converged or it==maxiter:break
            h=softmax(q,axis=1)
            z=(h.ravel()@X)/np.sum(g*h)
            old=f
        return z,f,it,converged
    a,b=fit(start),fit(-start)
    z=max((a,b),key=lambda q:q[1])
    return z[0],dict(loglike=z[1],iterations=z[2],converged=z[3],direction_gap=abs(a[1]-b[1]))
def methods(bank,index,balance):
    Q,R,U,g,pseudo=[x[index]for x in bank]
    W,C=whiten(R)
    B=W@Q@W.T;B=.5*(B+B.transpose(0,2,1))
    F=B/np.linalg.norm(B,axis=(1,2),keepdims=True)
    directions=np.stack([lead(v)for v in B])
    means={'mean':B.mean(0),'different':product_mean(B),'normalized':F.mean(0),
          'normalized_product':product_mean(F),'median':median(B),'projector':directions.T@directions}
    axes={name:lead(q)for name,q in means.items()}
    out={key:(W.T@u,False)for key,u in axes.items()}
    scale=np.sqrt(np.mean(R**2,axis=(1,2),keepdims=True))
    D,_=whiten(R/scale)
    out['rms']=(D.T@lead(D@np.mean(Q/scale**2,0)@D.T),False)
    if not balance:out['by_count']=(W.T@(W@pseudo.mean(0)),True)
    # Cell centering uses 25 degrees of freedom per subject. Changing the
    # scale here changes EM probabilities, not matrix eigenvectors.
    La=W*np.sqrt((R.shape[1]-25)/R.shape[1])
    X=U@La.T
    logs=[]
    for n in ['mean','different']:
        v,info=em(X,g,axes[n])
        if not np.linalg.norm(v)>0:raise ArithmeticError('zero EM')
        w=La.T@(v/np.linalg.norm(v))
        out['em_'+n]=(w,True);out['cubic_em_'+n]=(w,False)
        logs.append(dict(initialization=n,**info))
    for key,(u,intrinsic)in out.items():
        out[key]=(u/np.sqrt(u@C@u),intrinsic)
    return out,logs

def run(base):
    src=sample(base,CORE)
    root=base/'s320';root.mkdir(exist_ok=True)
    for balanced in [False,True]:
        sub='equal' if balanced else 'all'
        bank,inputs0=prepare(src,balanced)
        filters=[];selectors=[];meta=[];logs=[]
        for case,j,a,b in splits(src):
            if case=='leave':continue
            m,l=methods(bank,a,balanced)
            logs.extend(dict(assay=case,sample=j,**v)for v in l)
            for name,(w,intrinsic)in m.items():
                meta.append(dict(assay=case,sample=j,method=name,intrinsic=intrinsic))
                filters.append(w);selectors.append(np.isin(np.arange(len(src)),b))
        X=np.stack(filters,axis=1)
        V=sign_all(inputs0,X)
        val=np.nansum(np.where(np.array(selectors).T,V,np.nan),0)
        u=pd.DataFrame(meta)
        u['score']=val
        W=X*np.where(u.intrinsic,1.,np.sign(val))
        if not balanced:
            # Reproduce previous answer-free fits, including the 128 repeats.
            fp=pd.read_csv(base/'s319/fit.csv')
            with np.load(base/'s319/lines.npz',allow_pickle=False)as data:P=data['directions']
            for q,key in [('mean','within_mean'),('different','within_cross')]:
                I=fp.index[(fp.method==key)&(fp.assay!='leave')]
                J=u.index[u.method==q]
                np.testing.assert_allclose(P[:,I],W[:,J],atol=1e-7,rtol=1e-6)
        u.to_csv(root/f'{sub}-fit.csv',index=False)
        pd.DataFrame(logs).to_csv(root/f'{sub}-em.csv',index=False)
        np.savez_compressed(root/f'{sub}-axis.npz',W=W)
        print(sub,'filters',len(u),'zeros',int((val==0).sum()),'converged',sum(v['converged']for v in logs),len(logs),flush=True)
        results=predict(base,W)
        assert np.max(results['ties'])==1
        # All forecasts have unique winners. Store one physical assignment and the
        # separate physical winners rather than a dense one-hot array.
        assert np.all((results['single']==0)|(results['single']==1))
        np.savez_compressed(root/f'{sub}-forecast.npz',people=results['test'],
            joint=results['permutations'][results['choice']].astype('i1'),separate=results['single'].argmax(-1).astype('i1'))
        del results
if __name__=='__main__':run(Path(sys.argv[1]))

