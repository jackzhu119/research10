"""S245. Two exact centered-energy partitions with finite time support."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from mark_clock import batch_meta,verified_open,ROOT
from thapa_native import indices,CH,CENTRAL
from native_clock import NAMES,PHASE
from thapa_history import streamed
from thapa_audit import trials
from sensor_increment import GRP,folds
from thapa_classify import lda,features
from choice_projection import first,spatial,EXTRA
from choice_bets import ranks

BANDS=[0,8,14,32,46,66,100,np.inf]
BINS=['total','between','within','slow','alpha','beta','low_high','line','high','above']
TERMS=['total','between','within','slow','alpha','beta','low_high','line','high','local','local_beta']
SECONDARY=['mean','symmetric','antisymmetric']
PE=['P_total','P_slow','P_mid','P_fast','P_within']
POWER=TERMS+SECONDARY+PE
ORDER=['before','lead1','pre','move','lead2']
CONTROLS=['rect','taper']

def decompose(x,taper=False):
    """Native 500 ms, both odd length 125 and even length 500 have 2 Hz bins."""
    n=x.shape[-1]
    if n not in (125,500):raise ValueError
    x=x.astype(float)-x.mean(-1,keepdims=True,dtype=float)
    if taper:
        h=np.hanning(n)
        x=x*h/np.sqrt(np.mean(h*h))
        x-=x.mean(-1,keepdims=True)
    power=(x*x).mean(-1)
    z=x.reshape(*x.shape[:-1],5,n//5)
    between=z.mean(-1).var(-1)
    within=z.var(-1).mean(-1)
    freq=np.fft.rfftfreq(n,1/(n*2))
    periodogram=(np.abs(np.fft.rfft(x,axis=-1))/n)**2
    periodogram[...,1:1+(n-1)//2]*=2
    periodogram[...,0]=0.
    p=np.stack([periodogram[...,(freq>=a)&(freq<b)].sum(-1) for a,b in zip(BANDS,BANDS[1:])],axis=-1)
    scale=np.maximum(power,1e-14)
    errors=[np.max(abs(p.sum(-1)-power)/scale),np.max(abs(between+within-power)/scale)]
    if max(errors)>1e-11:raise ArithmeticError
    return np.concatenate([power[...,None],between[...,None],within[...,None],p],axis=-1),errors

def arrays(signal):
    c=signal[...,indices(NAMES,CENTRAL),:]
    p=signal[...,indices(NAMES,GRP['Q']+GRP['A']),:]
    contrast=spatial()@c
    mean=c.mean(-2,keepdims=True)
    left=['F3','FC5','FC1','C3','CP5','CP1','P3']
    right=['F4','FC6','FC2','C4','CP6','CP2','P4']
    l,r=c[...,indices(CENTRAL,left),:],c[...,indices(CENTRAL,right),:]
    return np.concatenate([c,p,contrast,mean,(l+r)/np.sqrt(2),(l-r)/np.sqrt(2)],axis=-2)

def measures(e):
    c=e[:,:14];p=e[:,14:21];m=e[:,21:23]
    d={k:c[...,j]for j,k in enumerate(BINS[:9])}
    d.update(local=m[...,0],local_beta=m[...,5],mean=e[:,23:24,0],
        symmetric=e[:,24:31,0],antisymmetric=e[:,31:38,0],P_total=p[...,0],P_slow=p[...,3],
        P_mid=p[...,4:6].sum(-1),P_fast=p[...,6:9].sum(-1),P_within=p[...,2])
    return {k:np.log1p(v)for k,v in d.items()}

def energy(base):
    t,mu,power=trials(base,True)
    u=streamed(t)[0].reset_index(names='native')
    dim=(len(u),len(ORDER),38,len(BINS))
    en=np.full((2,*dim),np.nan)
    ix=indices(CH,NAMES)
    # Fill original clock features for before, pre and move. Replace early and
    # reach with lead1 and lead2. They cannot affect fitted pre regressions.
    old=features(mu,power)
    errors=[]
    for row in batch_meta(base).itertuples():
        a=verified_open(base,row,'native')
        np.testing.assert_equal(a['phase'],PHASE)
        v=t[(t.person==row.person)&(t.day==row.day)]
        for key in ['cue','trial','move','run']:np.testing.assert_equal(v[key].values,a[key])
        sel=v.valid.to_numpy()
        g=u[(u.person==row.person)&(u.day==row.day)]
        np.testing.assert_equal(g.native.values,v.index[sel])
        for j,term in enumerate(ORDER):
            q=PHASE.index(term)
            raw=a['signal'][sel,q].astype(float)
            b=arrays(raw)
            for k in range(2):
                e,err=decompose(b,k==1)
                en[k,g.index,j]=e
                errors.append(dict(fs=row.fs,setting=CONTROLS[k],window=term,spectral=err[0],time=err[1]))
            if term in ['lead1','lead2']:
                d=raw.reshape(len(g),len(ix),5,-1).mean(-1)
                old[g.native.values[:,None],j,np.array(ix)[None,:],:5]=d-d.mean(-1,keepdims=True)
                old[g.native.values[:,None],j,np.array(ix)[None,:],5]=np.log1p(raw.var(-1))
            else:
                np.testing.assert_allclose(np.log1p(en[0,g.index,j,:14,0]),
                   power[g.native.values,j][:,indices(CH,CENTRAL)],atol=1.e-7,rtol=0)
    assert np.isfinite(en).all()
    return u,old,en,pd.DataFrame(errors)

def process(base):
    pri=base/'s245';pri.mkdir(exist_ok=True)
    out=ROOT/'results/S245';out.mkdir(exist_ok=True)
    u,x,en,err=energy(base)
    err.groupby(['fs','setting','window'])[['time','spectral']].max().to_csv(out/'errors.csv')
    z,_=first(u,x)
    with np.load(base/'s242/extra.npz')as a:
        np.testing.assert_equal(a['index'],u.native.values)
        for k in [0,2,3]:np.testing.assert_allclose(a['z'][:,:,k],z[:,:,k],rtol=1e-11,atol=1e-9)
    y=u.y.to_numpy(int);parts=list(folds(u))
    with np.load(base/'s240/sensors.npz')as a:
        np.testing.assert_equal(a['index'],u.native.values)
        s=a['z']
    for j in [1,4]:
        for k,group in enumerate(GRP):
            if group not in 'QA':continue
            v=x[u.native,j][:,indices(CH,GRP[group])].reshape(len(u),-1)
            for tr,te in parts:s[te,k,j]=lda(v[tr],y[tr],v[te])
    # Only updated Q and A are needed for the two lead controls.
    s=s[:,[list(GRP).index(k)for k in 'QA']]
    e=np.full((2,len(u),len(ORDER),len(POWER),4),np.nan)
    for k in range(2):
        for j in range(len(ORDER)):
            if k and j!=2:continue
            val=measures(en[k,:,j])
            for l,kind in enumerate(POWER):
                v=val[kind]
                for tr,te in parts:e[k,te,j,l]=lda(v[tr],y[tr],v[te])
    eq=[]
    for i,q in enumerate(ORDER):
        assert np.isfinite(e[0,:,i]).all()
        b=e[0,:,i,0];a=z[:,EXTRA.index('V'),i]
        eq.append(dict(window=q,n=len(b),all_ranks_equal=(ranks(b)==ranks(a)).all(1).sum(),max_abs=np.max(abs(a-b))))
    assert np.isfinite(e[1,:,2]).all()
    np.savez_compressed(pri/'energy.npz',raw=en[0],bands=BINS,window=ORDER,index=u.native)
    np.savez_compressed(pri/'classifiers.npz',power=e,extra=z,sensors=s,names=POWER,windows=ORDER,index=u.native)
    pd.DataFrame(eq).to_csv(out/'consistency.csv',index=False)
    print(err[['time','spectral']].max().to_string());print(pd.DataFrame(eq).to_string(index=False))
if __name__=='__main__':process(Path(sys.argv[1]))
