"""S713. Freeze all fold and full-calibration scores before forward analysis."""
import time,warnings
from concurrent.futures import ProcessPoolExecutor
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
import numpy as np,pandas as pd
from forward_design import (NREP,NF,GROUPS,ALL,ARMS,ROSTER,NAMES,BASE,ROOT,DIR,SCORES,save,tab,digest,
        path,table,verify,verify_inputs,identity,inputs)
from official_p300 import examples,KINDS
from grenoble_train import packages
import benchmark_models as local


def fingerprint(job):
    files=[ROOT/f'protocols/S{n}.json'for n in (713,'713_inputs',714)]
    files+=[ROOT/'audit'/f'{n}.py'for n in ('forward_design','forward_refit','official_p300','benchmark_models')]
    files+=[path(job),ROOT/'src/flash_lda.py',ROOT/'results/S686/sources.csv']
    return digest(files)['sha256']


def support(f):
    tracked={};ids=np.empty((NREP,3,NF),int);unique=[]
    for j,arm,fold in np.ndindex(ids.shape):
        mask=f[j,arm]==fold
        tag=np.packbits(mask).tobytes()
        if tag not in tracked:
            tracked[tag]=len(unique);unique.append(mask)
        ids[j,arm,fold]=tracked[tag]
    return ids,unique


def train(task):
    x,y,z,policies=task
    if policies:
        a=[]
        with warnings.catch_warnings(record=True)as note:
            warnings.simplefilter('always')
            for m in policies:
                h=clone(m);h.fit(x,y)
                np.testing.assert_array_equal(h.classes_,[0,1])
                a.append(h.decision_function(z))
        return np.stack(a),len(note),sum(issubclass(t.category,ConvergenceWarning)for t in note),0.
    t=local.learn(x,y,z)
    return t['scores'],t['warnings'],t['convergence'],t['error']


def diagnostics(target,token):
    with np.load(target)as z:
        if z['token'].item()!=token:raise ValueError('Unmatched prior fit')
        return {k:z[k].item()for k in ('fits','planned','warnings','convergence','replay_gap','timing')}


def run(job):
    start=time.time()
    g,i,v=job
    token=fingerprint(job)
    target=path(job,SCORES)
    if target.exists():return dict(dataset=g,**diagnostics(target,token))
    raw=inputs(job)
    with np.load(path(job))as a:
        assert a['fingerprint'].item()==identity(raw)
        plans=a['fold']
    n,k,R,x,y,run,forward,_=raw
    policies=list(examples().values())if g in NAMES else None
    kinds=KINDS if policies else local.KINDS
    ids,masks=support(plans)
    # Fit each distinct bank once. Stable deterministic row order, validation
    # rows followed by the entire subsequent set. Neither scored label is passed.
    scores=[];fwd=[];count=0;conv=0;gap=0.
    for test in masks+[np.zeros(len(y),bool)]:
        z=np.concatenate([x[test],forward])
        value,a,b,t=train((x[~test],y[~test],z,policies))
        assert value.shape==(2,len(z))and np.isfinite(value).all()
        if test.any():
            scores.append(value[:,:test.sum()])
            fwd.append(value[:,test.sum():])
        else:final=value
        count+=a;conv+=b;gap=max(gap,t)
    meta=dict(fits=2*(len(masks)+1),planned=2*(ids.size+1),warnings=count,convergence=conv,
           replay_gap=gap,timing=time.time()-start)
    offset=np.cumsum([0]+[int(t.sum())for t in masks])
    save(target,token=token,ids=ids,kinds=kinds,offset=offset,validation=np.concatenate(scores,axis=1),
         future=np.stack(fwd),full=final,**meta)
    assert diagnostics(target,token)==meta
    print(*job,meta['fits'],'fits',count,'warnings',conv,'convergence',round(meta['timing'],2),'s',flush=True)
    return dict(dataset=g,**meta)


def main():
    packages();verify_inputs();verify()
    priority=['Guger','Lee','Won','Eye','Matrix','ALS']
    jobs=sorted(ALL,key=lambda job:(ROSTER[job[0]].index(job[1]),priority.index(job[0]),job[2]))
    with ProcessPoolExecutor(4)as pool:
        df=pd.DataFrame(pool.map(run,jobs))
    t=df.groupby('dataset').agg({'fits':'sum','planned':'sum','warnings':'sum','convergence':'sum',
                                  'timing':'sum','replay_gap':'max'}).reset_index()
    assert t.planned.sum()==216*(8*3*5+1)*2
    tab(713,'validation',t)
    tab(713,'fits',table(SCORES))
    verify(SCORES)
    print(t.to_string(index=False))


if __name__=='__main__':main()
