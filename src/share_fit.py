"""S319. Why did changing donors destroy the unlabelled interaction axis?

Let B_i = W Q_i W' be whitened interaction energy matrices on n donors.
The alternative line is the largest eigenvector of the symmetric mean
of B_i B_j over *different* donors. The product of the sum less the
sum of squares computes this in one pass. For a fixed common whitening
and independent donors it targets the square of the mean matrix in the
iid case. If B_i = a_i u u' + t_i v_i v_i' and all the unit directions
u, v_1,...,v_n are orthogonal, this equals mean_{i!=j}(a_i a_j) u u'
even if one t_i is arbitrarily large. In the usual mean a single t_i
larger than sum(a_i) can determine the leading direction. Correlated
or nonorthogonal private directions need not cancel. Statistics using
an estimated W need not have independent donors after whitening.
No designated targets enter this stage.
"""
import numpy as np
import scipy.linalg as la
import pandas as pd
from sklearn.covariance import oas
from pathlib import Path
from itertools import permutations
import sys
from orient_fit import sample,split,inputs,second,predictability
from single_response import signal,CORE,VIS,prior
from single_display import design
from orientation import Lmat

def product_mean(B):
    n=len(B)
    if n<2:raise ValueError('need at least two')
    z=B.sum(0)
    t=(z@z-(B@B).sum(0))/(n*(n-1))
    return .5*(t+t.T)
def components(base,rows):
    out=[];sets=[]
    for key,r in rows.items():
        a=inputs(r);sets.append(a)
        Q=second(a)
        R=np.vstack([x-x.mean(0)for x in a])
        _,_,M,_=design(r['letters'])
        x=M@signal(r['post'])
        with np.load(base/'s288kernels'/(key+'.npz'),allow_pickle=False)as z:
            np.testing.assert_array_equal(z['letters'],r['letters'])
            full=x.T@z['full']@x
        out.append((Q,R,x,full))
    return [np.stack(v)for v in zip(*out)],sets
def axes(bank,index):
    Q,R,X,F=[v[index]for v in bank]
    for label,base in [('within',R),('total',X)]:
        C,s=oas(np.vstack(base),assume_centered=True)
        W=la.solve_triangular(la.cholesky(C,lower=True),np.eye(len(C)),lower=True)
        for rule,M in [('mean',Q),('cross',Q)]+([('full',F)]if label=='total'else []):
            B=W@M@W.T
            B=.5*(B+B.transpose(0,2,1))
            H=product_mean(B)if rule=='cross'else B.mean(0)
            w,v=la.eigh(H)
            u=v[:,-1];p=W.T@u
            Y=B@u;energy=Y@u
            total=np.dot(Y.sum(0),Y.sum(0))
            shared=(total-np.sum(Y**2))/(len(Y)*(len(Y)-1))
            meta=dict(method=label+'_'+rule,eigen1=w[-1],eigen2=w[-2],snorm=s,
                 anatomy=np.sign(prior()@(C@p)),support=shared,
                 agreement=(total-np.sum(Y**2))/((len(Y)-1)*np.sum(Y**2)),
                 energy=energy.mean(),largest=np.max(np.abs(energy))/np.sum(np.abs(energy)),
                 positive=(energy>0).mean(),self=np.mean(np.sum(Y**2,1)))
            yield p,meta,energy
def splits(rows):
    people=list(rows)
    a,b,_=split(rows,CORE)
    g,h=[[people.index(v)for v in seq]for seq in (a,b)]
    yield 'primary',0,g,h
    yield 'exchange',0,h,g
    for i in range(20):yield 'leave',i,g[:i]+g[i+1:],h
    r=np.random.default_rng(3190926)
    for j in range(64):
        a=r.permutation(40)
        yield 'random',2*j,list(a[:20]),list(a[20:])
        yield 'random',2*j+1,list(a[20:]),list(a[:20])
def sign_all(folders,X):
    """Equivalent projections to interaction([u@w[:,None] ...]) for many w."""
    v=[]
    P=Lmat(5)
    for cells in folders:
        if not predictability(cells):
            v.append(np.full(X.shape[1],np.nan));continue
        means=[];noise=[];third=[]
        for y in cells:
            x=y@X
            n=len(x)
            means.append(x.mean(0));r=x-means[-1]
            noise.append(np.sum(r*r,0)/(n*(n-1)))
            third.append(np.sum(r**3,0)/(n*(n-1)*(n-2)))
        u=P@np.stack(means)
        a=np.sum(u**3,0)-3*np.sum(np.stack(noise)*((P**2).T@u),0)+2*((P**3).sum(0)@np.stack(third))
        v.append(a)
    return np.stack(v)

def make_fit(base):
    train=sample(base,CORE)
    bank,cells=components(base,train)
    names=list(train)
    logs=[];selectors=[];projections=[];energies=[]
    for tag,j,f,g in splits(train):
        assert not set(f)&set(g)
        for v,info,e in axes(bank,f):
            logs.append(dict(assay=tag,sample=j,**info))
            selectors.append(np.isin(np.arange(len(train)),g))
            wave=np.full(len(train),np.nan);wave[f]=e
            energies.append(wave)
            projections.append(v)
    X=np.stack(projections,axis=1)
    t=sign_all(cells,X)
    mask=np.asarray(selectors)
    weights=np.where(mask,t.T,np.nan)
    choice=np.sign(np.nansum(weights,1))
    signed=X*choice
    for i,meta in enumerate(logs):
        meta['sign']=choice[i]
        meta['against_anchor']=choice[i]*meta['anatomy']
        meta['positive_sign_share']=np.nanmean(np.sign(weights[i])*choice[i])
    return pd.DataFrame(logs),signed,X,np.stack(energies),weights,names

def predict(base,axes):
    test=sample(base,VIS);n=len(test)
    W=np.array(list(permutations(range(5))))
    # Save fractional ties for both orientations before accessing the answer file.
    obs=np.zeros((2,n,axes.shape[1],5,5),np.float64)
    marg=np.zeros_like(obs)
    choices=np.zeros((2,n,axes.shape[1]),np.int16)
    ties=np.zeros_like(choices)
    I=np.eye(5)[W].reshape(len(W),-1)
    zero=0
    for i,a in enumerate(test.values()):
        letters=a['letters']
        assert np.array_equal(np.sort(letters,1),np.tile(np.repeat(np.arange(5),8),(5,1)))
        y=signal(a['post'])
        H=np.eye(25)[(np.arange(5)[:,None]*5+letters).ravel()]
        # Balanced design. All candidate codes have the same residual norm.
        D=(Lmat(5)@(H.T@y))@axes
        # Compute denominator of projected signal independently of which code is chosen.
        centroid=H@(H.T@y/8)
        res=y-centroid
        norm2=np.sum((res@axes)**2,0)+np.sum(D**2,0)/8
        norm=np.sqrt(norm2)
        U=np.divide(D,norm,out=np.zeros_like(D),where=norm>0)
        scores=(I@U/np.sqrt(32.)).T
        if i==0:
            words,_,M,V=design(letters)
            np.testing.assert_array_equal(words,W)
            np.testing.assert_allclose(np.linalg.norm(V,axis=0),np.sqrt(32.))
            before=M@y@axes
            direct=(V.T@before)/np.sqrt(32)
            direct=np.divide(direct,norm,out=np.zeros_like(direct),where=norm>0)
            np.testing.assert_allclose(scores,direct.T,atol=1e-9)
        for z,d in enumerate([1,-1]):
            val=scores*d
            keep=(val>=val.max(1,keepdims=True)-1e-12)
            ties[z,i]=keep.sum(1)
            choices[z,i]=val.argmax(1)
            obs[z,i]=((keep@I)/keep.sum(1,keepdims=True)).reshape(-1,5,5)
            s=d*U.T.reshape(-1,5,5)
            winning=s>=s.max(-1,keepdims=True)-1e-12
            marg[z,i]=winning/winning.sum(-1,keepdims=True)
        zero+=np.sum(norm==0)
    return dict(test=np.asarray(list(test)),joint=obs,single=marg,choice=choices,ties=ties,permutations=W)
def run(base):
    d=base/'s319';d.mkdir(exist_ok=True)
    notes,P,V,U,T,keys=make_fit(base)
    assert len(notes)==750 and np.isfinite(P).all()
    for assay,tag in [('primary','core'),('exchange','core_swap')]:
        ix=notes.index[(notes.assay==assay)&(notes.method=='within_mean')].item()
        with np.load(base/f's291fits/{tag}.npz',allow_pickle=False)as f:
            np.testing.assert_allclose(P[:,ix],f['moment'],rtol=1e-5,atol=1e-7)
    notes.to_csv(d/'fit.csv',index=False)
    np.savez_compressed(d/'lines.npz',directions=P,lines=V,energies=U,orientation=T,donors=keys)
    print(notes.iloc[:10][['assay','method','eigen1','largest','agreement','against_anchor']].round(5).to_string(index=False),flush=True)
    Z=predict(base,P)
    np.savez_compressed(d/'forecasts.npz',**Z)
    print('forecasts',Z['joint'].shape,'ties above one',np.sum(Z['ties']>1),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))

