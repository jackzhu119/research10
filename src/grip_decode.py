"""S249. Three-class cross-block forecast after grip instruction.
The offset is a strictly historical comparator. It need not be the true law.
Structural zeros stay zero even for high classifier scores.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from grip_seam import load,PHASES,CHANNELS,indices,ROOT,corrected
from thapa_native import CENTRAL
from grip_native import EYE,EMG
from thapa_classify import lda
from choice_bets import ranks
from choice_logit import tie_score

NAMES=['Q','A','K','C','V','pT','pE','pR','T','E','R']
BASE=['Q','A','K','pT','pE','pR']
MODELS={'quota':[],'Q':['Q'],'A':['A'],'K':['K'],'C':['C'],'M':BASE}
MODELS.update({'M'+k:BASE+[k]for k in ['C','V','T','E','R']})
PHASE_SET=['led_pre','touch_pre','hold']
def feature(x,e,name):
    if name in ['Q','A','K','C','V']:
        ch={'Q':EYE,'A':EMG,'K':EYE+EMG,'C':CENTRAL,'V':CENTRAL}[name]
        v=x[:,indices(CHANNELS,ch)]
        if name=='V':return v[:,:,-1]
        return v.reshape(len(v),-1)
    ch=EYE+EMG if name.startswith('p')else CENTRAL
    col={'E':1,'T':0,'R':3}[name[-1]]
    return np.log1p(e[:,indices(CHANNELS,ch),1,col])

def folds(s):
    for pid,q in s.groupby('person',sort=False):
        for level in [1,2,3]:
            tr=q[q.block==(3-level)] if level<3 else q[q.block<=2]
            te=q[q.block==level]if level<3 else q[q.block>2]
            if len(te):yield tr.index.values,te.index.values

def first(s,x,e):
    z=np.full((len(s),3,len(NAMES)),np.nan);flags=[]
    y=s.y.values.astype(int)
    parts=list(folds(s))
    for j,name in enumerate(NAMES):
        data=feature(x,e,name)
        if not np.isfinite(data).all():raise ValueError
        for tr,te in parts:
            miss=len(np.unique(y[tr]))<3
            a=np.zeros((len(te),3)) if miss else lda(data[tr],y[tr],data[te],3)
            z[te,:,j]=ranks(a)
            flags.append(dict(method=name,n=len(te),missing=miss,held=s.block.values[te[0]]>2))
    assert np.isfinite(z).all()
    return z,pd.DataFrame(flags)

def objective(w,d,y,o):
    l=log_softmax(o+d@w,axis=-1)
    val=.5*(w@w)-l[np.arange(len(l)),y].sum()
    v=np.exp(l);v[np.arange(len(l)),y]-=1.
    grad=w+v.ravel()@d.reshape(-1,len(w))
    return val,grad
def fit(d,y,o):
    if not np.isfinite(o[np.arange(len(o)),y]).all():raise ValueError('impossible label')
    if not d.shape[-1]:return np.zeros(0),0.
    ans=minimize(objective,np.zeros(d.shape[-1]),args=(d,y,o),jac=True,method='L-BFGS-B',
                 options=dict(ftol=2e-14,gtol=1e-8,maxcor=30,maxls=60,maxiter=800))
    gap=.5*(ans.jac@ans.jac)/len(d)
    if not np.isfinite(gap) or gap>1e-7:raise ArithmeticError
    return ans.x,gap
def priorlog(p):
    return np.log(p,where=p>0,out=np.full_like(p,-np.inf))
def old_present(s):
    q=s.groupby(['person','block'],sort=False).position.diff().eq(1)
    return q.values

def forecast(s,v,p,prior):
    tr=s.block.le(2).values
    first=old_present(s)
    y=s.y.values.astype(int);people=s.person.values
    o=priorlog(p if prior=='quota'else np.ones_like(p)/3.)
    assert np.isfinite(o[np.arange(len(o)),y]).all()
    rows=[];wd=[];logits=np.full((len(s),len(MODELS),3),np.nan)
    for j,(name,labels) in enumerate(MODELS.items()):
        features=np.ascontiguousarray(v[...,[NAMES.index(k)for k in labels]])
        for pid in np.unique(people):
            learn=tr&(people!=pid);test=np.flatnonzero(~tr&(people==pid))
            if not len(test):continue
            w,gap=fit(features[learn],y[learn],o[learn])
            wd.append(dict(person=pid,method=name,prior=prior,training=learn.sum(),gap=gap))
            for which in ['current','adjacent','previous']:
                te=test if which=='current'else test[first[test]]
                if not len(te):continue
                a=te-1 if which=='previous'else te
                q=log_softmax(o[te]+features[a]@w,axis=1)
                if which=='current':logits[te,j]=q
                np.testing.assert_allclose(np.exp(q).sum(1),1.)
                if not np.array_equal(np.isfinite(o[te]),np.isfinite(q)):raise ArithmeticError
                ll=q[np.arange(len(te)),y[te]];assert np.isfinite(ll).all()
                rows.append(dict(prior=prior,method=name,person=pid,subset=which,n=len(te),
                    accuracy=tie_score(q,y[te]).mean(),nats=ll.mean()+np.log(3),
                    brier=(1-2*np.exp(ll)+(np.exp(q)**2).sum(1)).mean()))
    return pd.DataFrame(rows),pd.DataFrame(wd),logits[~tr]
def run(j):
    keep=np.isfinite(x[:,j]).all((1,2))
    s=u[keep].reset_index(names='native')
    a,b=first(s,x[keep,j],e[keep,j])
    frames=[];fits=[];scores={}
    for prior in ['quota','uniform']:
        r,w,q=forecast(s,a,quota[keep],prior)
        frames.append(r);fits.append(w);scores[prior]=q
    np.savez_compressed(pri/(PHASES[j]+'.npz'),index=s.native[s.block>2].values,methods=list(MODELS),
              rank_index=s.native.values,ranks=a,scores=NAMES,**scores)
    return pd.concat(frames).assign(window=PHASES[j]),pd.concat(fits).assign(window=PHASES[j]),b.assign(window=PHASES[j])

def tests(h):
    p=h.pivot(index='person',columns=['method','window'],values='nats')
    return corrected({j+' '+a+'-'+b:p[a,j]-p[b,j]for a,b in [('M','quota'),('MC','M'),('ME','M'),('MR','M')]for j in PHASE_SET})
def main(base):
    global u,x,e,quota,pri
    pri=base/'s249';pri.mkdir(exist_ok=True)
    out=ROOT/'results/S249';out.mkdir(exist_ok=True)
    u,x,e,quota=load(base)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork'))as pool:
        a=list(pool.map(run,range(len(PHASES))))
    h,f,b=[pd.concat(g,ignore_index=True)for g in zip(*a)]
    h.to_csv(pri/'scores.csv',index=False);f.to_csv(pri/'calibration.csv',index=False)
    b.groupby(['window','method','held']).agg(folds=('n','size'),n=('n','sum'),missing=('missing','sum')).to_csv(out/'coverage.csv')
    f.groupby(['window','method','prior']).agg(people=('person','size'),min_train=('training','min'),
                     max_excess=('gap','max')).to_csv(out/'fits.csv')
    s=h.groupby(['prior','subset','window','method']).agg(people=('person','size'),n=('n','sum'),accuracy=('accuracy','mean'),
                  nats=('nats','mean'),brier=('brier','mean'))
    s.to_csv(out/'summary.csv')
    z=tests(h[(h.prior=='quota')&(h.subset=='current')]);z.to_csv(out/'tests.csv',index=False)
    t=pd.concat([tests(q).assign(prior=k,subset=i) for (k,i),q in h.groupby(['prior','subset'])if (k,i)!=('quota','current')])
    t.to_csv(out/'secondary.csv',index=False)
    print(s.loc['quota','current'].accuracy.unstack().round(4).to_string())
    print(z[['test','estimate','lo','hi','positive','holm_p','holm_sign_p']].round(6).to_string(index=False))
if __name__=='__main__':main(Path(sys.argv[1]))
