"""S591. First quiet block of the Graz competition 2a BNCI release.

Sources in catalog/graz_originals.csv; sensor order via Brunner et al.,
description.pdf fig. 3 and S135. This is offline binary transfer, not a
competition entry. No eye channel enters any covariance or decision.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from rest_sources import BASE,ROOT,CHECK,CHANNELS,baseline,signals,covs,store,digest,tab
from multisite_source import GRAZ
from concurrent.futures import ProcessPoolExecutor


def one(t):
    n,f,sha=t
    name=BASE/'external'/f
    assert digest(name)==sha
    v='TE'.index(f[3])+1
    raw=loadmat(name,simplify_cells=True)['data']
    sel=[GRAZ.index(i)for i in CHANNELS]
    assert 0<=min(sel) and max(sel)<22 and len(set(sel))==14
    hz=250
    for w in raw:
        assert w['fs']==hz and w['X'].shape[1]==25
        assert list(w['classes'])==['left hand','right hand','feet','tongue']
    rest=len(raw)-6
    assert rest==(1 if f=='A04T.mat' else 3)
    assert all(len(w['trial'])==len(w['y'])==0 for w in raw[:rest])
    quiet={}
    if rest==3:
        for j,k in enumerate(['rest','closed']):
            x=raw[j]['X'][:,sel].T
            assert x.shape[1]>=hz*21 and np.isfinite(x).all()
            quiet[k]=baseline(x,hz)
    collection=[]
    for run,w in enumerate(raw[rest:],1):
        trial=w['trial'].astype(int)-1
        labels=w['y'].astype(int)
        assert np.array_equal(np.bincount(labels),[0,12,12,12,12])
        ix=labels<=2
        assert len(trial)==48 and trial[0]>=0 and np.min(np.diff(trial))>=hz*6
        ids=trial[ix]+2*hz
        x=w['X'][:,sel].T
        assert np.isfinite(x).all() and ids[-1]+hz<=x.shape[1]
        z,fs=signals(x,hz)
        assert fs==hz
        pos=ids[:,None]+np.arange(hz)
        def part(q):
            return covs(z[:,q].transpose(1,0,2))
        collection.append((labels[ix]-1,part(pos-hz),part(pos),w['artifacts'][ix].astype(int)))
    y,pre,task,flags=[np.concatenate(u)for u in zip(*collection)]
    assert np.bincount(y).tolist()==[72,72] and set(flags)<={0,1}
    notes=dict(dataset='Graz',visit=v,phase='MI',fs=hz,baseline_blocks=rest-1,
               legacy_sha=sha,flagged=int(flags.sum()),channels=len(sel),eye_in=0,run_count=6)
    if quiet:
        store(f'graz-{n:02d}-{v}',notes,y,task=task,pre=pre,run=np.repeat(np.arange(1,7),24),
              ordinal=np.arange(1,145),**quiet)
    return dict(**notes,eligible=int(bool(quiet)),file=f,recorded=len(y),first=len(raw[0]['X']))


def run():
    t=pd.read_csv(ROOT/'catalog/graz_originals.csv').set_index('file')
    assert digest(BASE/'external'/'A.pdf')==t.loc['A.pdf','sha256']
    args=[(int(f[1:3]),f,r.sha256)for f,r in t.iterrows()if f.startswith('A')and f.endswith('.mat')]
    assert len(args)==18
    with ProcessPoolExecutor(3)as p:r=pd.DataFrame(p.map(one,args))
    assert r.flagged.sum()==246 and r.recorded.sum()==2592 and r.eligible.sum()==17
    e=r[r.eligible==1]
    out=BASE/'s591check';out.mkdir(exist_ok=True)
    r.to_csv(out/'manifest.csv',index=False)
    assert (r[r.eligible==0].file=='A04T.mat').all()
    seals=sorted(CHECK.glob('graz-??-?.json'));assert len(seals)==17
    stamp=hashlib.sha256(''.join(digest(f)for f in seals).encode()).hexdigest()
    summary=dict(sessions=18,original=int(r.recorded.sum()),total_flagged=int(r.flagged.sum()),
        available=len(e),people=9,pairs=8,events=int(e.recorded.sum()),flagged=int(e.flagged.sum()),
        source_seal=stamp)
    print(summary)
    tab(591,'source',[summary])


if __name__=='__main__':run()
