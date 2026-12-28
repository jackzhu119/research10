"""S585. Freeze per-event scores and recover the display key with optional withheld ordering."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from openbmi_speller import FEATURE
from openbmi_table import OB, NATIVE, ROOT, BASE, tab, name, digest, JOBS, codebook
from erp_script import OUT as FIRST, MODES, signature as old_signature
from order_external import RESULT
from rotation_decomposition import save

OUT=BASE/'s585out'
PANEL=36
EVENTS=60
HEADS=['shrink32','oas4']
PRIOR=['personal','marginal','script','unrelated']


def lda(X,y):
    """Equal-prior class-centered shrinkage toward trace / dimension."""
    x=np.asarray(X,float)
    y=np.asarray(y,dtype=int)
    if set(y)!={0,1}or len(y)!=len(x):raise ValueError('two classes required')
    n,d=x.shape
    mu=np.stack([x[y==r].mean(0)for r in (0,1)])
    e=x-mu[y];e-=e.mean(0)
    s=e.T@e
    t=np.eye(d)*np.trace(s)/d
    # trace of all-ones times fourth moment, independent matrix check below.
    var=(np.square((e*e).sum(1)).sum()-(s*s).sum()/n)/(n-1)
    gamma=np.clip(n*var/np.square(s-t).sum(),0.,1.)
    C=((1-gamma)*s+gamma*t)/(n-1)
    w=np.linalg.solve(C,mu[1]-mu[0])
    alt=np.linalg.pinv(C,hermitian=True)@mu.T
    residual=np.max(abs(w-(alt[:,1]-alt[:,0])))
    np.testing.assert_allclose(w,alt[:,1]-alt[:,0],atol=1.e-7,rtol=1.e-7)
    v=e**2
    np.testing.assert_allclose(((v.T@v-s*s/n)/(n-1)).sum(),var,rtol=1.e-10)
    return w,gamma,residual


def counts(y):
    h=y.sum(0).astype(float)
    return np.log((h+.5)/(len(y)-h+.5))


def join(scores,position,swap):
    """Position is a within-command temporal rank. No event roles used."""
    z=np.asarray(scores)
    u=np.asarray(position)
    assert u.shape==z.shape and u.shape[1]==EVENTS
    inside=np.all(u>=0,axis=1)
    assert np.all(inside|np.all(u<0,axis=1))
    assert (np.sort(u[inside],axis=1)==np.arange(EVENTS)).all()
    k=np.argsort(u,axis=1)
    if swap:k[:,[0,1]]=k[:,[1,0]]
    return np.where(inside[:,None],np.take_along_axis(z,k,axis=1),0.)


def grouped(scores,group,time,swap):
    """Output is keyed by recovered groups, not by the original row order."""
    z=np.asarray(scores).ravel()
    if (group<0).all():return np.empty((0,60)),np.empty((0,60),int)
    assert np.min(group)>=0 and np.array_equal(np.bincount(group),np.full(36,60))
    ix=np.lexsort((time,group)).reshape(36,60)
    assert (np.diff(time[ix],axis=1)>0).all()
    if swap:ix[:,[0,1]]=ix[:,[1,0]]
    return z[ix],ix


def inputs():
    assert digest(list(FEATURE.glob('*.npz')))==pd.read_csv(ROOT/'results/S585/feature_seal.csv').iloc[0].to_dict()
    g=pd.read_csv(ROOT/'results/S570/seal.csv').set_index('kind')
    for row in old_signature():
        k=row.pop('kind')
        assert g.loc[k].to_dict()==row
    assert digest(list((RESULT/OB).glob('*.npz')))==pd.read_csv(ROOT/'results/S572/open_seal.csv').iloc[0].to_dict()
    cu=pd.read_csv(ROOT/'results/S566/seal.csv').set_index('tag').loc['mapping'].to_dict()
    assert digest(list((NATIVE/'mapping').glob('*.npz')))==cu
    codebook()


def blind(job):
    p,v=job
    cal=name(OB,p,v,'train')
    key=name(OB,p,v,'test')
    with np.load(NATIVE/'mapping'/cal)as a:
        y=a['source_order'].astype(int).reshape(-1,60)
        t=a['t'].reshape(-1,60)
    swap=bool(np.mean(t[:,0]>t[:,1])>.5)
    assert (y.sum(1)==10).all()and len(y)==33
    # The fixed external upper comparator. It is never used to fit LDA.
    donor=np.load(NATIVE/'mapping'/name(OB,1,1,'test'))['source_order'].astype(int).reshape(36,60)
    w,g,e=lda(np.load(FEATURE/cal)['x'],y.ravel())
    eeg=(np.load(FEATURE/key)['x']@w).reshape(36,60)
    weak=np.load(FIRST/'predictions'/key)['eeg']
    data=dict(w=w,shrink32=eeg,oas4=weak,personal=counts(y),marginal=counts(donor),
              script=donor,unrelated=y[np.arange(36)%33],swap=swap,gamma=g,residual=e)
    with np.load(FIRST/'graphs'/key)as graph,np.load(RESULT/OB/key)as cert:
        for mode in MODES:
            k=mode+'_packet'
            pos=graph[k]
            group=cert[mode+'_distinct_group'];time=cert[mode+'_distinct_time']
            data[mode+'_covered']=(pos>=0).all(1)
            for head in HEADS:
                z=data[head]
                data[mode+'_'+head]=join(z,pos,swap)
                anon,ix=grouped(z,group,time,swap)
                data[mode+'_anonymous_'+head]=anon
                data[mode+'_index']=ix
    assert all(np.isfinite(x).all()for x in data.values())
    save(OUT/key,**data)
    return g,e


def seal():
    return digest([OUT/name(OB,p,v,'test')for p,v in JOBS])


def run():
    inputs()
    with ProcessPoolExecutor(3)as ex:
        r=np.array(list(ex.map(blind,JOBS)))
    s=seal();tab(585,'blind',[s])
    tab(585,'numeric',[dict(gamma_min=r[:,0].min(),gamma_max=r[:,0].max(),max_pinv_difference=r[:,1].max())])
    print(s,r.min(0),r.max(0))


if __name__=='__main__':run()
