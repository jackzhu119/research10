"""S697. Match windows, external donor people, number of regression parameters,
loss and task scoring. No hyperparameter search or changes to deployed models.
"""
from functools import lru_cache
import sys
import numpy as np,pandas as pd
from scipy.linalg import helmert
from scipy.special import expit
from first_order import BASE,ROOT,tab
from quiet_transfer import (combos,study,donors,path,labels,prior,ext,check,
        confirm_sources,PANEL,MDM)
from quiet_risk import rates,brier,_fit
from direction_audit import first,adjust,dataset,compare,stats
from typing_packets import digest
from rotation_decomposition import save

OUT=BASE/'s697forecast'
CHECK=BASE/'s697assessment'
RAW=[key for key in combos()if key[2]=='raw']
METHODS=['margin','asymmetry','concentration']
SITES=tuple(ext.MOTOR)


def ratio(quiet):
    """Average log ratio of C3 and C4 under the same seven-site mean reference."""
    x=np.asarray(quiet)
    if x.ndim!=3 or x.shape[1:]!=(6,6):raise ValueError('Seven-site contrast matrices required')
    h=helmert(7)
    scatter=h.T@x@h
    np.testing.assert_allclose(scatter.sum(-1),0.,atol=1.e-12)
    diag=np.diagonal(scatter,axis1=-2,axis2=-1)
    i=SITES.index('C3');j=SITES.index('C4')
    if not np.isfinite(diag).all()or np.min(diag[:,[i,j]])<=0:raise ValueError('Undefined asymmetry')
    return np.log(diag[:,i]/diag[:,j]).mean()


@lru_cache(1)
def population():
    return ext.load_head(7)


def features(g,h,k):
    if g in PANEL:
        old=dict((b,a)for a,b in prior.roster(g))[k]
        obj=prior.subject(old)
        classifier=prior.Fitted(obj['x'],prior.target(old),obj['quiet'],h)
        with np.load(prior.REST/(k+'.npz'))as z:
            assert tuple(z['sites'])==SITES
            quiet=z['native']
        score=classifier.score(quiet)
    else:
        assert h=='mdm'and g in MDM
        raw=ext.verified(k)['rest']
        quiet=ext.measured(raw,ext.subset(ext.FULL,ext.MOTOR))
        score=population().raw(quiet).mean(0)
    with np.load(path(g,h,'raw',k))as z:
        bits=z['quiet']
    assert len(bits)==(10 if g in PANEL else 20)
    np.testing.assert_array_equal(bits,score>0)
    return [score.mean(),ratio(quiet),abs(2*bits.mean()-1)]


def design(z,common):
    return np.column_stack((np.tile(np.eye(2),(len(z),1)),
           (z[:,None]*np.array([1.,1. if common else -1.])).ravel()))


def model(x,e,test,common):
    mu=x.mean();sd=x.std()
    assert np.isfinite(x).all()and sd>0
    a=design((x-mu)/sd,common)
    t=_fit(a,e.ravel())
    z=expit(a@t)
    np.testing.assert_allclose(a.T@(z-e.ravel()),0,atol=1.e-9,rtol=0)
    # Undo source centering. Slopes in original feature units.
    v=t.copy();v[2]/=sd
    v[:2]-=v[2]*mu*np.array([1.,1. if common else -1.])
    q=expit(design(test,common)@v)
    np.testing.assert_allclose(q,expit(design((test-mu)/sd,common)@t),atol=1.e-13,rtol=0)
    return q.reshape(-1,2),v


def errors(g,h):
    out=[]
    for k in study(g):
        with np.load(path(g,h,'raw',k))as z:
            out.append(rates(labels(g,k),z['task']))
    return np.stack(out)


def file(g,h):
    return OUT/f'{g}-{h}.npz'


def seal():
    return digest([file(g,h)for g,h,_ in RAW])


def predict():
    check();confirm_sources()
    x={(g,h):np.stack([features(g,h,k)for k in study(g)])for g,h,_ in RAW}
    for g in PANEL:np.testing.assert_array_equal(x[g,'tangent'][:,1],x[g,'csp'][:,1])
    params=[];counts=[]
    for g,h,_ in RAW:
        src=donors(g)
        assert all(set(study(g)).isdisjoint(study(v))for v in src)
        obs=np.concatenate([x[v,h]for v in src])
        e=np.concatenate([errors(v,h)for v in src])
        preds=[];models=[]
        for j,m in enumerate(METHODS):
            p,t=model(obs[:,j],e,x[g,h][:,j],m=='concentration')
            preds.append(p);models.append(t)
            params.append(dict(panel=g,head=h,method=m,donor_people=len(e),
                         left=t[0],right=t[1],slope=t[2],common=int(m=='concentration')))
        counts.append(dict(panel=g,head=h,people=len(study(g)),windows=len(study(g))*(10 if g in PANEL else 20),
                           disagreements=0,sources='+'.join(src),donor_people=len(e)))
        save(file(g,h),features=x[g,h],models=models,predictions=np.stack(preds),methods=METHODS)
    tab(697,'seal',[seal()]);tab(697,'coverage',counts);tab(697,'models',params)
    print(pd.DataFrame(counts).to_string(index=False))


def assess():
    check()
    assert seal()==pd.read_csv(ROOT/'results/S697/seal.csv').iloc[0].to_dict()
    results=[]
    for key in RAW:
        g,h,_=key
        q,p,_,e,y,w=dataset(key)
        with np.load(file(g,h))as f:
            assert f['methods'].tolist()==METHODS
            v=f['predictions']
            features=f['features']
        np.testing.assert_array_equal(features[:,2],abs(2*q.mean(1)-1))
        gain=compare(p,v,e)
        first_gain=np.stack([first(ref,y,w)-first(p,y,w)for ref in v])
        save(CHECK/f'{g}-{h}.npz',components=gain,first=first_gain)
        for j,m in enumerate(METHODS):
            z=gain[j]
            a=brier(p,e).mean(1);b=brier(v[j],e).mean(1)
            np.testing.assert_allclose(b-a,z.sum(1),rtol=0,atol=1.e-15)
            results.append(dict(panel=g,head=h,reference=m,bit=a.mean(),baseline=b.mean(),
                 **stats(b-a,697),level=z[:,0].mean(),direction=z[:,1].mean(),
                 first_gain=first_gain[j].mean()))
    assert len(results)==21
    tab(697,'primary',adjust(results))
    print(pd.DataFrame(results)[['panel','head','reference','mean','lo','hi','holm']].to_string(index=False))


if __name__=='__main__':{'seal':predict,'assess':assess}[sys.argv[1]]()
