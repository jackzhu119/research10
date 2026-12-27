"""S459. Censored outgoing interval, no requirement to reconstruct the total order.

Blind input is only a stack of epochs. The paired score intervention moves
complete recorded contexts, keeping their empirical distribution and all
within-epoch evidence intact. 'Noise' uses an independent continuous signal.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from relative_times import (views,decode,FS,MIN_ROWS,MODES,OFFSETS,HOME as FULL)
from additional_marker_sources import HOME as RAW,filenames
from first_order import BASE,tab
from marker_inference import read,adjust,folds_by_subject,event_fit
from appliance_eeg import idx,interval
from neighbor_spans import auc
from frozen_schedule import erp_cache,nested_erp
from composition_scores import sign_test
from rotation_decomposition import save
from terminal_observers import density
from five_codes import votes,data
from relative_scores import OUT as REF

HOME=BASE/'s459views'
OUT=BASE/'s459out'
MAIN=['timing','gain','noise_yoke','sign_yoke']

def successor(graph):
    """Minimum positive suffix-to-prefix shift or zero (no observed successor)."""
    if len(graph)==0 or graph.shape!=(len(graph),)*2 or (graph<0).any():
        raise ValueError('invalid overlap graph')
    q=np.where(graph>0,graph,np.inf).min(axis=1)
    return np.where(np.isfinite(q),q,0).astype(int)

def extract(name,path):
    who=int(name.split('_')[1]);dev=name.split('_')[2].split('.')[0]
    file=HOME/dev/('%02d.npz'%who)
    if file.exists():return
    A=loadmat(path)['data']
    if A.shape[0]<A.shape[1]:A=A.T
    X=A[:,1:17]
    t=np.flatnonzero((A[:,18]>0)|(A[:,19]>0)).reshape(-1,12)
    features=[];checks=[]
    with np.load(FULL/dev/('%02d.npz'%who))as f:before=f['predicted']
    for k,u in enumerate(t):
        rng=np.random.default_rng([458,who,1 if dev=='PC'else 2,k])
        wave=views(X,u,rng)
        node=[]
        for j,m in enumerate(MODES):
            p=rng.permutation(12)
            s,G,c,err=decode(wave[m],m,p,rng)
            assert np.array_equal(before[k,j],s)
            q=successor(G)
            node.append(q)
            dt=np.r_[np.diff(u),0] if m!='reverse'else np.r_[0,np.diff(u)]
            limit=len(OFFSETS)-(0 if m=='raw'else 1)-MIN_ROWS
            oracle=np.where(dt>limit,0,dt)
            audit=dict(person=who,device=dev,mode=m,n=len(q),present=np.sum(q!=0),expected=np.sum(oracle>0),
                      equal=np.sum(oracle==q),wrong=np.sum((q!=oracle)&(q!=0)),censor_miss=np.sum((q==0)&(oracle>0)))
            checks.append(audit)
        features.append(np.asarray(node))
    save(file,lag=np.asarray(features))
    pd.DataFrame(checks).to_csv(file.with_suffix('.csv'),index=False)

def make():
    for j,file in enumerate(filenames('vr')):
        p=RAW/'vr'/('%02d'%(1+j//6))/file
        extract(file,p)
    q=pd.concat(pd.read_csv(p)for p in HOME.glob('*/*.csv'))
    assert len(q)==42*60*len(MODES)
    r=q[q.person!=1].groupby(['device','mode']).agg(people=('person','nunique'),
       **{k:(k,'sum')for k in ['n','present','expected','equal','wrong','censor_miss']})
    tab(459,'checks',r.reset_index())
    print(r.to_string(),flush=True)

def fit(X,P,Y,who):
    """OOF calibration for the EEG and same held-person partition for all arms."""
    h=folds_by_subject(who)
    T=X[:,MODES.index('sign')]
    cache=erp_cache(P,Y,h)
    E=np.full(Y.shape,np.nan)
    A=np.full(X.shape,np.nan)
    J=np.full(X.shape,np.nan)
    B=np.full(Y.shape,np.nan)
    mix=[]
    for k in range(5):
        tr=h!=k;te=~tr
        xx=nested_erp(P,h,cache,k)
        E[te]=xx[te]
        oof=np.full(Y.shape,np.nan)
        for j in range(5):
            if j==k:continue
            dev=tr&(h!=j)
            oof[h==j]=density(T[dev],Y[dev],T[h==j])
        assert np.isfinite(oof[tr]).all()
        w=event_fit(np.stack([xx[tr],oof[tr]],axis=-1),Y[tr])
        mix.append(w)
        A[te]=density(T[tr],Y[tr],X[te])
        J[te]=A[te]*w[1]
        B[te]=E[te]*w[0]
    assert np.isfinite(E).all()and np.isfinite(A).all()and np.isfinite(J).all()
    return E,A,J,B,np.array(mix)

def block_offsets(who):
    """One session per person, 12 blocks x 5 repetitions. Return all 12 alignments."""
    q=np.arange(len(who)).reshape(-1,12,5)
    assert np.all(np.ptp(who[q],axis=(1,2))==0)
    assert len(np.unique(who))==len(q)
    r=np.stack([np.roll(q,k,axis=1).ravel()for k in range(12)])
    assert np.array_equal(who[r],np.broadcast_to(who,r.shape))
    assert np.all(np.sort(r,1)==np.arange(len(who)))
    return r

def predict(E,A,J,B,C,who):
    shifts=block_offsets(who)
    out={'eeg':E,'chance':np.zeros_like(E)}
    for j,key in enumerate(MODES):
        z=J[:,j]
        out[key]=A[:,j]
        out['joint_'+key]=B+z
        out['neutral_'+key]=B+z.mean(1,keepdims=True)
        out['mean_'+key]=B+z[shifts].mean(0)
        out['off_'+key]=B[None]+z[shifts[1:]]
        out['timeoff_'+key]=A[shifts[1:],j]
    return out

def decode_votes(s,C,target,keep,m):
    scores=s if s.ndim==3 else s[None]
    # Route only after the chronology features and intervention are final.
    ordered=np.take_along_axis(scores,np.argsort(C,axis=1)[None],axis=2)
    if m==5:ordered=ordered.reshape(len(scores),-1,5,12).sum(2)[:,keep]
    else:assert m==1
    v=votes(ordered.reshape(-1,12)).reshape(len(scores),-1,36)
    return v[:,np.arange(len(target)),target].mean(0)

def run():
    _,m,z=read('vr');out=[];effects=[];comp=[]
    for dev in ['PC','VR']:
        ii=np.flatnonzero((m.phase==dev)&(m.person!=1))
        who=m.person.to_numpy()[ii];people=np.unique(who)
        Y,C,target,keep=data(dev,people)
        np.testing.assert_array_equal(Y,z['labels'][ii])
        q=[]
        for i in people:
            with np.load(HOME/dev/('%02d.npz'%i))as a:q.append(a['lag'])
        X=np.concatenate(q)
        E,A,J,B,mix=fit(X,z['post'][ii],Y,who)
        with np.load(REF/(dev+'.npz'))as f:np.testing.assert_allclose(E,f['E'],rtol=0,atol=1e-7)
        save(OUT/(dev+'.npz'),E=E,A=A,J=J,B=B,mix=mix,who=who)
        S=predict(E,A,J,B,C,who)
        for r in [1,5]:
            if r==1:
                choices=np.sort(C[Y].reshape(-1,2),axis=1)
                y=6*choices[:,0]+choices[:,1]-6
                p=who
            else:
                y=target[keep];p=who[::5][keep]
            meta=dict(device=dev,m=r,people=len(np.unique(p)),commands=len(p))
            d=pd.DataFrame({k:decode_votes(v,C,y,keep,r)for k,v in S.items()})
            for v in ('neutral_sign','neutral_raw','joint_disjoint','off_disjoint'):
                np.testing.assert_allclose(d[v],d.eeg,atol=1.e-10)
            comp.append(dict(**meta,min_coefficient=mix[:,0].min(),noise_vote_changed=int(np.sum(
                 np.abs(d.joint_noise-d.joint_sign)>1e-10)),neutral_error=np.abs(d.neutral_sign-d.eeg).max()))
            d=d.groupby(p).mean()
            idxs=idx(dev,[0]*len(d),seed=459)
            for name,s in d.items():out.append(dict(**meta,model=name,**interval(s.to_numpy(),idxs)))
            cmps=[('sign','chance','timing'),('joint_sign','eeg','gain'),('joint_noise','off_noise','noise_yoke'),
                  ('joint_sign','off_sign','sign_yoke'),('joint_sign','joint_noise','real_over_noise'),
                  ('joint_noise','eeg','noise_gain'),('joint_sign','mean_sign','orbit'),
                  ('joint_sign','neutral_sign','neutral'),('sign','timeoff_sign','timing_yoke'),
                  ('noise','timeoff_noise','noise_timing_yoke'),('joint_raw','eeg','raw_gain')]
            for left,right,key in cmps:
                x=(d[left]-d[right]).to_numpy();pos,neg,a=sign_test(x)
                effects.append(dict(**meta,contrast=key,pos=pos,neg=neg,p=a,**interval(x,idxs)))
    primary=[v for v in effects if v['contrast']in MAIN and v['m']==5]
    assert len(primary)==8
    for x,a in zip(primary,adjust([v['p']for v in primary])):x['holm']=a
    for tag,h in [('scores',out),('effects',effects),('primary',primary),('parity',comp)]:tab(459,tag,h)
    print(pd.DataFrame(out).pivot(index=['device','m'],columns='model',values='estimate')[
        ['sign','noise','eeg','joint_sign','joint_noise','off_sign','off_noise','joint_disjoint']].round(4).to_string())

if __name__=='__main__':make();run()
