"""S241. Separating influence of covariate units from restrictions on choice utility.
The rank is an exact function of the entire age vector. It cannot add information
to an unrestricted function of that vector. The scientific contrast concerns
*additive* item-level age, vs a context effect from the other options.
"""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from scipy.optimize import minimize
from choice_rng import load,grid,grade
from choice_logit import histories,fit
from thapa_native import ROOT
from thapa_history import corrected

SPECS={'lag':(0,1,2),'rank':(0,1,3),'joint':(0,1,2,3),
       'spline':(0,1,2,4,5,6,7,8,9),'spline_rank':(0,1,2,3,4,5,6,7,8,9)}
FAMILY=[('joint','lag'),('joint','rank'),('spline_rank','spline'),('cat_joint','cat_age'),
        ('cat_joint','cat_rank'),('white_joint','white_lag'),('white_joint','white_rank')]

def data(y):
    v=[];categories=[]
    for choices in y:
        age,r,_,_=histories(choices,9)
        a=np.log2(age[1:])
        v.append(np.stack([np.eye(9)[choices[:-1]],grid()[choices[:-1]],a,r[1:]/8,
              *[np.maximum(0,a-j)for j in range(1,7)]],axis=-1))
        categories.append(np.stack([age[1:],r[1:]],axis=-1))
    return np.stack(v),np.stack(categories)

def transform(x,white=False):
    x=x.reshape(-1,x.shape[-1])
    gram=x.T@x/len(x)
    if white:
        v,u=np.linalg.eigh(gram)
        keep=v>len(v)*np.finfo(float).eps*v.max()
        if not keep.any():return np.empty((x.shape[1],0))
        return u[:,keep]/np.sqrt(v[keep])
    rms=np.sqrt(np.diag(gram))
    return np.diag(np.divide(1.,rms,out=np.zeros_like(rms),where=rms>0))

def linear(x,y,v,white):
    b=transform(x,white)
    if b.shape[1]==0:return np.zeros(x.shape[-1]),0.,log_softmax(v[...,0]*0,axis=-1)
    weights,gap=fit(x@b,y)
    w=b@weights
    return w,gap,log_softmax(v@w,axis=-1)

def catloss(w,x,y,levels):
    z=x@w[:x.shape[-1]]
    for a in levels:z+=w[a]
    l=log_softmax(z,axis=-1)
    val=.5*(w@w)-l[np.arange(len(y)),y].sum()
    d=np.exp(l);d[np.arange(len(y)),y]-=1
    grad=w.copy()
    grad[:x.shape[-1]]+=d.ravel()@x.reshape(-1,x.shape[-1])
    for a in levels:grad+=np.bincount(a.ravel(),weights=d.ravel(),minlength=len(w))
    return val,grad

def categorical(x,y,v,t,h,cols):
    """Only current training levels. Unseen held level has zero coefficient.
    Row centering of one-hot indicators cancels exactly in the softmax."""
    b=transform(x)
    a=x@b;u=v@b
    scale=x.shape[-1];levels=[];held=[]
    for i in cols:
        # A dense vector of integer levels, zero on levels absent in training.
        # They do not change the solution and carry zero into future trials.
        maxlevel=int(t[...,i].max())
        levels.append(t[...,i]+scale)
        held.append(np.where(h[...,i]<=maxlevel,h[...,i]+scale,-1))
        scale+=1+maxlevel
    res=minimize(catloss,np.zeros(scale),args=(a,y,levels),method='L-BFGS-B',jac=True,
         options=dict(ftol=2e-14,gtol=1e-8,maxiter=1200,maxls=60,maxcor=40))
    gap=(res.jac@res.jac)*.5/len(y)
    if not np.isfinite(gap) or gap>1e-7:raise ArithmeticError((res.message,gap))
    w=np.r_[res.x,0.]
    z=u@w[:x.shape[-1]]
    for q in held:z+=w[q]
    return gap,log_softmax(z,axis=-1)

def train(x,cat,y,idx,scope,cohort):
    h=idx if scope=='self' else idx%5
    r=[];fits=[]
    for label in np.unique(h):
        te=h==label;tr=te if scope=='self' else ~te
        a=x[tr,:99].reshape(-1,9,10);v=x[te,99:]
        t=cat[tr,:99].reshape(-1,9,2);c=cat[te,99:]
        ytr=y[tr,1:100].ravel();truth=y[te,100:]
        a=a-a.mean(1,keepdims=True);v=v-v.mean(2,keepdims=True)
        def record(name,lq,gap,lag=np.nan,rank=np.nan):
            z=grade(lq,truth)
            for j,i in enumerate(idx[te]):
                r.append((i,name,z['nats'][j],z['accuracy'][j],z['brier'][j]))
            fits.append((label,name,len(ytr),gap,lag,rank))
        for model,keys in SPECS.items():
            for white in ([False] if model.startswith('spline')else [False,True]):
                p,gap,logq=linear(a[...,keys],ytr,v[...,keys],white)
                w=dict(zip(keys,p))
                record(('white_' if white else '')+model,logq,gap,w.get(2,np.nan),w.get(3,np.nan))
        for tag,cols in [('cat_age',[0]),('cat_rank',[1]),('cat_joint',[0,1])]:
            gap,q=categorical(a[...,:2],ytr,v[...,:2],t,c,cols)
            record(tag,q,gap)
    scores=pd.DataFrame(r,columns=['id','model','nats','accuracy','brier']).assign(scope=scope,cohort=cohort)
    f=pd.DataFrame(fits,columns=['fold','model','n','objective_gap','lag','rank']).assign(scope=scope,cohort=cohort)
    return scores,f

def run(job):
    base,name,scope=job
    y,idx=load(base)[0][name]
    x,cat=data(y)
    return train(x,cat,y,idx,scope,name)

def main(base):
    out=ROOT/'results/S241';out.mkdir(exist_ok=True)
    pri=base/'s241';pri.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4)as pool:
        a=list(pool.map(run,[(base,name,scope)for name in ['human','atmospheric']for scope in ['self','outside']]))
    h=pd.concat([v[0]for v in a]);f=pd.concat([v[1]for v in a])
    h.to_csv(pri/'performance.csv',index=False);f.to_csv(pri/'fits.csv',index=False)
    s=h.groupby(['cohort','scope','model']).agg(unit=('id','size'),nats=('nats','mean'),accuracy=('accuracy','mean'),brier=('brier','mean'))
    s.to_csv(out/'summary.csv')
    g=f.groupby(['cohort','scope','model']).agg(fits=('fold','size'),lag=('lag','mean'),rank=('rank','mean'),
        lag_pos=('lag',lambda a:np.sum(a>0)),rank_pos=('rank',lambda a:np.sum(a>0)),max_gap=('objective_gap','max'))
    g.to_csv(out/'fit.csv')
    effects=[]
    for name,a in h.groupby('cohort'):
        q=a.pivot(index='id',columns=['scope','model'],values='nats')
        effects.append(corrected({scope+' '+b+'-'+c:q[scope,b]-q[scope,c]for scope in ['self','outside'] for b,c in FAMILY}).assign(cohort=name))
    z=pd.concat(effects);z.to_csv(out/'tests.csv',index=False)
    print(s.loc['human'].nats.unstack('scope').round(5).to_string())
    print(z[z.cohort=='human'][['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
    print(g.loc['human'].reset_index().query("model in ['joint','white_joint','spline_rank']").round(5).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
