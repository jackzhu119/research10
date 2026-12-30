"""S694. Deterministic full out-of-fold prediction for all three study units."""
import hashlib,time,warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from importlib.metadata import version
from collections import Counter
import numpy as np,pandas as pd
from sklearn.base import clone
from official_p300 import examples,KINDS,spec
from grenoble import (NATIVE,SPLITS,FITTED,DRAWS,ARMS,receipt,verify,record,
             path,save,sessions,main_cohort,tab,ROOT)
from grenoble_design import confirm,check


def packages():
    env=pd.read_csv(ROOT/'results/S686/sources.csv',dtype=str)
    assert spec()==env.sha256.iloc[0]
    for _,r in env.iloc[1:].iterrows():
        assert version(r.package)==r.version
    return env


def signature(job):
    src=[Path(__file__),Path(__file__).with_name('official_p300.py'),
         ROOT/'results/S686/sources.csv',ROOT/'protocols/S694.json',
         path(NATIVE,*job),path(SPLITS,*job)]
    h=hashlib.sha256()
    for f in src:
        with f.open('rb')as fh:h.update(hashlib.file_digest(fh,'sha256').digest())
    return h.hexdigest()


def fit(recording,folds,models):
    x=recording['x'];y=recording['y'];b=recording['block']
    assert len(models)==len(KINDS)==2 and x.shape==(len(y),16,128)
    score=np.full((len(folds),len(ARMS),len(models),len(y)),np.nan)
    counts=Counter()
    for d,plan in enumerate(folds):
        check(y,b,plan)
        with warnings.catch_warnings(record=True)as caught:
            warnings.simplefilter('always')
            for a,f in enumerate(plan):
                s=score[d,a]
                for j in range(5):
                    test=f==j
                    train=~test
                    assert np.isnan(s[:,test]).all()
                    X=x[train];Y=y[train];T=x[test]
                    for k,p in enumerate(models):
                        clf=clone(p).fit(X,Y)
                        np.testing.assert_array_equal(clf.classes_,[0,1])
                        pred=clf.decision_function(T)
                        assert pred.shape==(len(T),)and np.isfinite(pred).all()
                        s[k,test]=pred
            counts.update((w.category.__name__,str(w.message))for w in caught)
    assert np.isfinite(score).all()
    return score,counts


def process(job):
    g,i=job
    start=time.time();p=path(FITTED,*job);h=signature(job)
    if not p.exists():
        models=examples()
        assert list(models)==list(KINDS)
        r=record(NATIVE,*job);q=record(SPLITS,*job)['fold']
        assert q.shape==(DRAWS,3,len(r['y']))
        v,c=fit(r,q,list(models.values()))
        if c:
            pd.DataFrame([dict(category=k,message=m,count=n)for (k,m),n in c.items()]).to_csv(
                p.with_suffix('.warnings.csv'),index=False)
        save(p,token=h,scores=v,warnings=sum(c.values()))
    z=record(FITTED,*job)
    assert z['token'].item()==h and np.isfinite(z['scores']).all()
    n=z['scores'].shape[-1]
    assert z['scores'].shape==(DRAWS,3,2,n)
    w=int(z['warnings'].item())
    print(g,i,'events',n,'fits',DRAWS*30,'warnings',w,'s',round(time.time()-start),flush=True)
    return dict(dataset=g,primary=int(main_cohort(g,i)),people=1,events=n,fits=DRAWS*30,
                stored=z['scores'].size,warnings=w)


def checked():
    confirm()
    verify(FITTED,694,'fits')


def main():
    packages();confirm()
    FITTED.mkdir(exist_ok=True)
    keys=sorted(sessions(),key=lambda k:-path(NATIVE,*k).stat().st_size)
    with ProcessPoolExecutor(max_workers=4)as pool:
        a=pd.DataFrame(pool.map(process,keys))
    summary=a.groupby(['dataset','primary']).sum().reset_index()
    design=pd.read_csv(ROOT/'results/S694/design.csv')
    assert summary.fits.sum()==design.fits.sum()
    assert summary.stored.sum()==2*design.events.sum()
    assert summary.events.sum()==pd.read_csv(ROOT/'results/S693/coverage.csv').events.sum()
    tab(694,'reproduction',summary)
    tab(694,'fits',[receipt(FITTED)])
    checked()
    print(summary.to_string(index=False))


if __name__=='__main__':main()
