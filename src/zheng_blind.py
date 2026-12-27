"""S539: direct frozen transfer to native Zheng RSVP, no stimulus metadata in matcher."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from zheng_source import STORE,verify,features
from zheng_forecast import OUT as FIX,check,load
from native_pair_bias import one_fold,CASES,SPLITS
from prompt_calibration import calibrate
from rotation_decomposition import save
from waveform_overlap import compatible,partition
from varying_overlap import varying
from typing_packets import digest

OUT=BASE/'s539out'
WAVES=BASE/'s539waves'


def project(a):
    return (a-a[:,:200].mean(1,keepdims=True)).astype(np.float32)


def prepare(j):
    f=f'{j:03d}.npz'
    d=load([j])
    with np.load(STORE/f)as q:
        np.testing.assert_array_equal(q['tick'],d['tick'].ravel())
        np.testing.assert_array_equal(q['y'],d['y'].ravel())
        i,=np.flatnonzero(q['names']=='Pz')
        x=q['pz'].astype(float)*q['scale'][i]+q['base'][i]
        t=q['tick'][:,None]+np.arange(-200,600)
    assert t.min()>=0 and t.max()<len(x)
    order=np.random.default_rng([539,j,0]).permutation(len(t))
    rng=np.random.default_rng([539,j,2])
    save(WAVES/f,recorded=project(x[t])[order],
             shared=project(rng.standard_normal(len(x))[t])[order],
             independent=project(rng.standard_normal(t.shape))[order])
    save(OUT/'ordering'/f,order=order)


def blind(j):
    f=f'{j:03d}.npz'
    output={}
    with np.load(WAVES/f)as x:
        for mode in CASES:
            a=x[mode]
            edges=varying(a[:,:,None],compatible(a))
            # Group/time calls are kept for a separate validation and
            # are never supplied to the isolated training-neighbor probe.
            g,t=partition(len(a),edges)
            output[mode]=edges;output[mode+'_group']=g;output[mode+'_time']=t
    save(OUT/'graph'/f,**output)


def graph(j,mode):
    f=f'{j:03d}.npz'
    with np.load(OUT/'graph'/f)as z:e=z[mode].astype(int)
    with np.load(OUT/'ordering'/f)as z:order=z['order']
    e[:,:2]=order[e[:,:2]]
    return e


def features_for(files):
    mats=[]
    for j in files:
        with np.load(STORE/f'{j:03d}.npz')as d:mats.append(features(d))
    return np.concatenate(mats)


def edges_for(files):
    graphs={}
    for m in CASES:
        edges=[]
        for i,j in enumerate(files):
            e=graph(j,m)
            e[:,:2]+=i*1400
            edges.append(e)
        graphs[m]=np.concatenate(edges)
    return graphs


def folds(d,mode):
    p=d['block'if mode=='component'else 'part'].ravel()
    for h in np.unique(p):
        te=p==h
        tr=~te if mode!='purged'else d['purged'][:,:,h].ravel()
        assert te.any()and tr.any()and not (te&tr).any()
        yield h,te,tr


def predict(job):
    p,files=job
    x=features_for(files)
    graphs=edges_for(files)
    d=load(files)
    y=d['y'].ravel()
    assert x.shape==(8400,744)
    centroid=x.reshape(len(y),12,62).mean(1)
    result={}
    for mode in SPLITS:
        scores=np.full((len(x),11),np.nan)
        coef=[];report=[]
        for h,te,tr in folds(d,mode):
            w,err=calibrate(x[tr],y[tr])
            coef.append(w)
            s=x[te]@w
            scores[te,0]=s
            betas=[]
            for j,m in enumerate(CASES):
                contacts,beta=one_fold(y,tr,te,graphs[m])
                betas.append(beta)
                scores[te,3*j+1:3*j+3]=contacts
                scores[te,3*j+3]=s+beta*contacts[:,0]
            v=centroid[tr];b=y[tr]
            scores[te,10]=centroid[te]@(v[b].mean(0)-v[~b].mean(0))
            report.append((h,tr.sum(),te.sum(),err,*betas))
        assert np.isfinite(scores).all()
        result[mode]=scores;result[mode+'_fit']=np.stack(coef);result[mode+'_training']=np.array(report)
    save(OUT/'scores'/f'{p:03d}.npz',**result)


def tasks():
    d=check()
    return [(p,h.file.to_numpy())for p,h in d.groupby('person')]


def run():
    d=verify()
    np.testing.assert_array_equal(check()[['file','person','dyad','session','run']].to_numpy(),
                         d[['file','person','dyad','session','run']].to_numpy())
    with ProcessPoolExecutor(3)as pool:
        for method in (prepare,blind):
            for i,_ in enumerate(pool.map(method,range(84)),1):
                if i%20==0:print(method.__name__,i,flush=True)
    with ProcessPoolExecutor(2)as pool:
        for i,_ in enumerate(pool.map(predict,tasks()),1):
            if i%4==0:print('predict',i,flush=True)
    tab(539,'inputs',[dict(group=w,**digest(list(p.glob('*.npz'))))for w,p in
         [('waves',WAVES),('ordering',OUT/'ordering'),('graph',OUT/'graph')]])
    s=digest(list((OUT/'scores').glob('*.npz')))
    tab(539,'seal',[s]);print(s)


if __name__=='__main__':run()
