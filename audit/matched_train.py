"""S689 score ledgers. Fit exactly the two previously frozen example pipelines.
Each mixed test score is from a fresh fit. Reuse complete command fits with an
identical training set within that session. No threshold or early stopping.
"""
import hashlib,warnings,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from sklearn.base import clone
import numpy as np,pandas as pd
from matched_design import (load,confirm,record,tab,ROOT,BASE,DRAW,REPS,PLAN,FIT,KINDS,
                            path,sessions,save,seal)
from moabb_source import NATIVE,sha
from official_p300 import examples

SCORE=BASE/'s689fits'
DIAG=BASE/'s689quality'


def signature(key):
    paths=[Path(__file__),Path(__file__).with_name('official_p300.py')]
    paths.extend(path(folder,*key)for folder in (DRAW,NATIVE,PLAN,FIT))
    h=hashlib.sha256()
    for p in paths:h.update(bytes.fromhex(sha(p)))
    return h.hexdigest()


def quality(file):
    with np.load(file)as z:
        return {k:z[k].item()for k in ('mixed','grouped','warnings','preexisting','gap')}


def worker(key):
    g,i,s=key
    name=path(SCORE,g,i,s)
    token=signature(key)
    if name.exists():
        with np.load(name)as z:
            if z['token'].item()!=token:raise ValueError('Unmatched score input')
        return dict(dataset=g,**quality(name))
    start=time.time()
    r=record(*key);z=load(*key)
    x=r['x'];y=r['y'];n=r['n']*r['R'];m=len(y)
    c=np.arange(m)//n
    with np.load(path(PLAN,*key))as data:original=data['command']
    with np.load(path(FIT,*key))as data:earlier=np.stack([data['command_'+h]for h in KINDS])
    pipes=list(examples().values())
    mixed=np.full((REPS,2,m),np.nan)
    preexisting=0;gap=0.
    def predict(test):
        score=[]
        for pipe in pipes:
            clf=clone(pipe)
            clf.fit(x[~test],y[~test])
            assert np.array_equal(clf.classes_,[0,1])
            score.append(clf.decision_function(x[test]))
        a=np.stack(score)
        assert a.shape==(2,int(test.sum()))and np.isfinite(a).all()
        return a
    with warnings.catch_warnings(record=True)as seen:
        warnings.simplefilter('always')
        packed=[];offset=[0]
        for held in z['banks']:
            test=held[c]
            val=predict(test)
            if any(np.array_equal(test,original==j)for j in range(5)):
                d=float(np.max(abs(val-earlier[:,test])))
                preexisting+=1
                gap=max(gap,d)
                assert d<1e-7
            packed.append(val)
            offset.append(offset[-1]+val.shape[1])
        if z['weights'].sum():assert preexisting==5
        for a,f in enumerate(z['event']):
            for j in range(5):
                test=f==j
                assert np.isnan(mixed[a][:,test]).all()
                mixed[a][:,test]=predict(test)
        assert np.isfinite(mixed).all()
    if len(seen):
        DIAG.mkdir(exist_ok=True)
        (DIAG/(name.stem+'.txt')).write_text('\n'.join(f'{e.category.__name__} {e.message}'for e in seen))
    save(name,token=token,events=mixed,packed=np.concatenate(packed,axis=1),offset=offset,
         warnings=len(seen),mixed=REPS*5*2,grouped=len(packed)*2,preexisting=preexisting,gap=gap)
    print(*key,'fits',REPS*10+2*len(packed),'warnings',len(seen),'seconds',round(time.time()-start),flush=True)
    return dict(dataset=g,**quality(name))


def verify():
    confirm()
    assert seal(SCORE)==pd.read_csv(ROOT/'results/S689/fits.csv').iloc[0].to_dict()


def main():
    confirm()
    jobs=sorted(sessions(),key=lambda k:-path(NATIVE,*k).stat().st_size)
    with ProcessPoolExecutor(max_workers=4)as pool:
        t=pd.DataFrame(list(pool.map(worker,jobs)))
    summary=t.groupby('dataset').agg({'mixed':'sum','grouped':'sum','warnings':'sum',
                                    'preexisting':'sum','gap':'max'}).reset_index()
    assert summary.mixed.sum()+summary.grouped.sum()==pd.read_csv(ROOT/'results/S689/design.csv').refits.sum()
    tab(689,'reproduction',summary)
    tab(689,'fits',[seal(SCORE)])
    verify()
    print(summary.to_string(index=False))


if __name__=='__main__':main()
