"""S704. Real pre-existing recordings. Entirely known, simulated missing sites.
Compile in one pass from archived contrast matrices and cross-check refitting
from retained physical channels. No held labels in compilation or scoring.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from prefix_transport import (BASE,ROOT,IDS,NAMES,KEEP,name,read,truth,save,receipt,verify,tab)
from typing_packets import digest
from portable_masks import MaskBank
from power_state import Fitted,HEADS
from rest_mdm import measured,subset
from prefix_forecast import OUT as FULL
from quiet_risk import rates

BANK=BASE/'s704bank'
OUT=BASE/'s704refit'


def filename(p,h):
    return BANK/f'p{p:02}-{h}.npz'


def weights():
    return digest([filename(i,h)for i in IDS for h in HEADS])


def pack(p):
    r=read(p)
    keep=KEEP[1]+KEEP[2]
    result=[];scores={}
    for h in HEADS:
        b=MaskBank.fit(r['task'][0],r['train'],NAMES,keep,h)
        path=filename(p,h)
        path.write_bytes(b.serialize())
        u=MaskBank.restore(path.read_bytes())
        assert u.serialize()==b.serialize()
        for m,sets in KEEP.items():
            bank=[];direct=[];delta=0.
            sc=np.stack([r[f'direct{m}'][j]for j in (1,2)],axis=1)
            for k,t in enumerate(sets):
                # Reference fit uses the independently measured subset, not
                # the projection used by the compiler. No future data.
                train=r[f'direct{m}'][0,k]
                n=len(t)-1
                placeholder=np.broadcast_to(np.eye(n)/n,(20,n,n))
                fit=Fitted(train,r['train'],placeholder,h)
                x=sc[k].reshape(-1,n,n)
                v=u.score(x,t)
                s=fit.score(x)
                delta=max(delta,float(np.max(abs(v-s))))
                bank.append(v);direct.append(s)
            x=np.stack(bank);z=np.stack(direct)
            flips=int(((x>0)!=(z>0)).sum())
            scores[f'{h}{m}']=np.stack([x,z])
            size=sum(u.coefficients(t).size for t in sets)
            result.append(dict(head=h,missing=m,people=1,sites=9-m,configurations=len(sets),
                   decisions=x.size,raw_fit_gap=delta,flips=flips,scalars=size,
                   payload=size*8,both_including_tags=path.stat().st_size))
    save(name(OUT,p),**scores)
    return result


def seal():
    verify()
    BANK.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4)as pool:
        a=pd.DataFrame([r for group in pool.map(pack,IDS)for r in group])
    assert a.decisions.sum()==104400 and len(a)==len(IDS)*4
    g=a.groupby(['head','missing'])
    for k in ['configurations','sites','scalars','payload','both_including_tags']:
        assert (g[k].nunique()==1).all()
    b=g.agg(people=('people','sum'),sites=('sites','first'),cases=('configurations','first'),
             decisions=('decisions','sum'),max_refit_diff=('raw_fit_gap','max'),flips=('flips','sum'),
             scalars=('scalars','first'),bytes=('payload','first'),both_including_tags=('both_including_tags','first')).reset_index()
    tab(704,'verification',b)
    tab(704,'weights',[weights()]);tab(704,'scores',[receipt(OUT)])
    print(b.to_string(index=False))


def confirm():
    assert weights()==pd.read_csv(ROOT/'results/S704/weights.csv').iloc[0].to_dict()
    assert receipt(OUT)==pd.read_csv(ROOT/'results/S704/scores.csv').iloc[0].to_dict()


def assess():
    confirm();verify(True)
    assert receipt(FULL)==pd.read_csv(ROOT/'results/S703/seal.csv').iloc[0].to_dict()
    rows=[]
    for i in IDS:
        with np.load(name(OUT,i))as f,np.load(name(FULL,i))as z:
            for j,h in enumerate(HEADS):
                for m,sets in KEEP.items():
                    b=f[f'{h}{m}'][0].reshape(len(sets),2,20)
                    for d,y in enumerate(truth(i)):
                        full=z['task'][d,j]>0
                        e=rates(y,full)
                        recall=np.stack([1-rates(y,w>0)for w in b[:,d]])
                        rows.append(dict(head=h,missing=m,records=1,intact=1-e.mean(),raw=recall.mean(),
                            lower=recall.min(1).mean(),intact_lower=1-e.max(),agreement=np.mean((b[:,d]>0)==full)))
    a=pd.DataFrame(rows)
    tab(704,'descriptive',a.groupby(['head','missing']).agg(records=('records','sum'),
        intact=('intact','mean'),raw=('raw','mean'),lower=('lower','mean'),
        intact_lower=('intact_lower','mean'),agreement=('agreement','mean')).reset_index())


if __name__=='__main__':{'freeze':seal,'evaluate':assess}[sys.argv[1]]()
