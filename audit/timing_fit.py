"""S692. All scores for the four sources on both fixed query sets."""
import warnings,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import clone
from timing_plan import (SPLIT,TRAIN,READ,REPS,verify,record,path,sessions,BASE,ROOT,KINDS,
                         save,seal,tab,ProcessPoolExecutor)
from moabb_source import NATIVE,sha
from official_p300 import examples


def fit(key):
    start=time.time()
    f=path(TRAIN,*key)
    token=hashlib.sha256(''.join(sha(p)for p in [
        Path(__file__),Path(__file__).with_name('official_p300.py'),
        path(NATIVE,*key),path(SPLIT,*key)]).encode()).hexdigest()
    if not f.exists():
        r=record(*key)
        with np.load(path(SPLIT,*key))as z:data=dict(z)
        x=r['x'];y=r['y']
        models=examples()
        score=np.full((REPS,len(KINDS),4,*data['query'].shape[1:]),np.nan)
        with warnings.catch_warnings(record=True)as notes:
            warnings.simplefilter('always')
            for j,(b,query,v)in enumerate(zip(data['common'],data['query'],data['source'])):
                # Sort all rows in acquisition order; query roles do not enter training.
                held=np.sort(query.ravel())
                positions=held.searchsorted(query.ravel())
                assert np.array_equal(held[positions],query.ravel())
                for a,slots in enumerate(v):
                    used=b.copy();used[slots]=True
                    assert used.sum()==b.sum()+slots.size and not used[held].any()
                    for i,h in enumerate(KINDS):
                        clf=clone(models[h])
                        clf.fit(x[used],y[used])
                        assert np.array_equal(clf.classes_,[0,1])
                        v0=clf.decision_function(x[held])
                        score[j,i,a]=v0[positions].reshape(query.shape)
        assert np.isfinite(score).all()
        if notes:
            (TRAIN/'notes').mkdir(exist_ok=True,parents=True)
            (TRAIN/'notes'/(f.stem+'.txt')).write_text('\n'.join(n.category.__name__+' '+str(n.message)for n in notes))
        save(f,scores=score,token=token,warnings=len(notes))
    with np.load(f)as z:
        assert z['token'].item()==token and np.isfinite(z['scores']).all()
        warnings_n=z['warnings'].item()
    print(*key,round(time.time()-start,1),'s warnings',warnings_n,flush=True)
    return dict(dataset=key[0],sessions=1,refits=REPS*4*len(KINDS),warnings=warnings_n)


def confirm():
    verify()
    assert seal(TRAIN)==pd.read_csv(ROOT/'results/S692/refit.csv').iloc[0].to_dict()


def main():
    verify()
    jobs=sorted(sessions(),key=lambda k:-path(NATIVE,*k).stat().st_size)
    with ProcessPoolExecutor(4)as pool:t=pd.DataFrame(list(pool.map(fit,jobs)))
    r=t.groupby('dataset').sum().reset_index()
    assert r.refits.sum()==pd.read_csv(ROOT/'results/S692/coverage.csv').models.sum()
    tab(692,'refit',[seal(TRAIN)])
    tab(692,'models',r)
    confirm()
    print(r.to_string(index=False))


if __name__=='__main__':main()
