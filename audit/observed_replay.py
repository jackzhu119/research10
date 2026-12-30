"""S667. Actual measured anomalous windows. First-block labels for local
heads only. No event label used to declare any flat observation.
"""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from rest_ready import load_head
from session_long import BASE,ROOT,signals,physical,sha,PROJ,save,tab,TS,moment,signal,target
from known_flat import AR,SRC,RAW,SITES,filekey,cases,digest
from known_loss import matrices,complete
from rest_mdm import measured,MOTOR
from power_state import Fitted,HEADS
from personal_quiet import hand_stats
from rest_compare import auc
RESULT=BASE/'s667replay'
NAMES=['as_is','spline','mean','conditional']


def state(key):
    meta=json.loads((TS/'meta'/(key+'.json')).read_text())
    p=RAW/(key+'.npz')
    assert sha(p)==meta['digital']
    with np.load(p)as z:
        np.testing.assert_array_equal(z['sites'],MOTOR)
        v=physical(z['data'],z['scale'],z['zero'])
    with np.load(AR/(key+'.npz'))as f:
        mask=f['constant']
        assert not f['quiet'][0].any()
    np.testing.assert_array_equal(mask,np.ptp(v[:,:,2500:],axis=-1)==0)
    q,early=signal(key)
    assert np.linalg.eigvalsh(q.mean(0)).min()>0
    w,fs=signals(v,1000)
    np.testing.assert_allclose(moment(w[...,2*fs:3*fs]),early,atol=2.e-10,rtol=0)
    x=moment(w[...,5*fs//2:])
    observed=np.flatnonzero(mask.any(1))
    with np.load(TS/'truth'/(key+'.npz'))as a:
        train=np.flatnonzero(a['group']==0)
        y=a['hand'][train]
    a=load_head(7)
    # S666 raw-margin convention (no quiet or adaptation offset).
    models={'population':lambda z:a.raw(z).mean(0)}
    if len(train)and train.max()<observed.min() and not mask[train].any() and set(y)=={0,1}:
        for k in HEADS:models[k]=Fitted(x[train],y,q,k).score
    arr=np.full((len(models),len(NAMES),len(observed)),np.nan)
    for j,pattern in enumerate(np.unique(mask[observed],axis=0)):
        missing=tuple(map(int,np.flatnonzero(pattern)))
        keep,T,J=matrices(missing)
        take=np.all(mask[observed]==pattern,axis=1)
        ix=observed[take]
        # Filter only the retained physical voltages.
        z,_=signals(v[ix][:,keep,:],1000)
        u=moment(z[...,5*fs//2:])
        np.testing.assert_allclose(u,measured(x[ix],T),atol=2.e-9,rtol=0)
        original={'as_is':x[ix],**complete(q,u,missing)}
        for t,m in enumerate(models.values()):
            for h,k in enumerate(NAMES):
                arr[t,h,take]=m(original[k])
    assert np.isfinite(arr).all()
    save(RESULT/(key+'.npz'),observed=observed,mask=mask[observed],scores=arr,
           names=NAMES,models=list(models),training=train)


def prepare():
    for row in cases():state(filekey(row))
    tab(667,'predictions',[digest(list(RESULT.glob('*.npz')))])


def score():
    assert digest(list(RESULT.glob('*.npz')))==pd.read_csv(ROOT/'results/S667/predictions.csv').iloc[0].to_dict()
    assert digest(list(SRC.glob('*.npz')))['sha256']==pd.read_csv(ROOT/'results/S667/source.csv').iloc[0]['hash']
    out=[]
    for r in cases():
        key=filekey(r)
        with np.load(RESULT/(key+'.npz'))as a:
            data=dict(a)
        y=target(key)[data['observed']]
        for j,h in enumerate(data['models']):
            for t,name in enumerate(data['names']):
                s=data['scores'][j,t]
                pred=s>0
                win=pred==y
                control=data['scores'][j,:2]>0
                right=control==y
                h1=hand_stats(y,pred)
                out.append(dict(pattern='-'.join(np.array(SITES)[data['mask'].any(0)]),
                       trials=len(y),people=1,left_count=(y==0).sum(),right_count=y.sum(),
                       fit=h,calibration=int(len(data['training']))if h!='population'else 0,
                       method=name,correct=win.sum(),ba=h1['ba'],left=h1['left'],right=h1['right'],auc=auc(y,s),
                       repaired=(win&~right[0]).sum(),lost=(~win&right[0]).sum(),
                       gained_vs_spline=(win&~right[1]).sum(),lost_vs_spline=(~win&right[1]).sum()))
    tab(667,'cases',out)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='score':score()
    else:raise ValueError()
