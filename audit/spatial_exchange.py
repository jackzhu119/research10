"""S631. Exchange only the covariance used for the missing spatial degree.
Recipient's quiet response fixes mean offsets even for operator swaps.
No true hand labels. Predicted decisions packed one bit per trial.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,time,sys
import numpy as np,pandas as pd
from rest_ready import (VIEWS,CHECK,digest,ROOT,BASE,tab,DEST,load_head,FULL,MOTOR,subset,measured,verify)
from rotation_decomposition import save
from typing_packets import digest as aggregate
from mi_replay import branch,Replay,lift

HERE=BASE/'s631pred'
COHORTS=['PhysioNet1_MI','Lee1_test','Dreyer1_MI','Cho1_MI','Lee2_test']


def data(k):
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    with np.load(f)as a:return a['rest'],a['task']


def panel():
    q=dict(verify())
    return {s:q[s]for s in COHORTS}


@lru_cache(None)
def references(keys):
    return np.stack([measured(data(k)[0],subset(FULL,MOTOR)).mean(0)for k in keys])


def donor_batch(head,precision,site,observations,center):
    # This function has only 5x5 observed contrast matrices for the task.
    assert observations.shape[1:]==(5,5)
    b,a,r=[np.stack(x)for x in zip(*[branch(q,site)[1:]for q in precision])]
    mid=np.einsum('gij,nji->gn',a,observations)/5.
    z=b[:,None]@observations@b[:,None].swapaxes(-2,-1)+mid[:,:,None,None]*r[:,None]
    z=z/z.trace(axis1=-2,axis2=-1)[...,None,None]
    # The same paired calibration for all donor operators.
    m=head.raw(z.reshape(-1,6,6)).mean(0).reshape(len(b),len(observations))
    return m[:,20:]-m[:,:20].mean(1,keepdims=True)+center


def predict(job):
    ds,keys,i,prior=job
    key=keys[i]
    f=HERE/(key+'.npz')
    if f.is_file():
        with np.load(f)as x:return x['n'].item(),x['resid'].item(),len(x['packed'])
    bank=references(keys)
    rest,task=data(key)
    head=load_head(7)
    full=measured(rest,subset(FULL,MOTOR))
    original=head.raw(full).mean(0)
    center=original.mean()-original.sum()/52.
    # Other-only common shape, not a model trained on study task labels.
    pooled=bank[np.arange(len(keys))!=i].mean(0)
    operators=np.concatenate([bank,pooled[None]])
    if prior:
        assert prior[i]==key.replace('-2-test','-1-test')
        before=references(prior)[i]
        operators=np.concatenate([operators,before[None]])
    precision=np.linalg.inv(operators)
    precision=(precision+precision.swapaxes(1,2))*.5
    assert np.isfinite(precision).all()and np.min(np.linalg.eigvalsh(precision))>0
    result=[]
    for j,site in enumerate(MOTOR):
        keep=[q for q in MOTOR if q!=site]
        projection=subset(FULL,keep)
        # The j-th task location is excluded upstream of the transfer code.
        seen=measured(np.concatenate([rest,task]),projection)
        pred=np.concatenate([donor_batch(head,precision[u:u+8],site,seen,center)
                             for u in range(0,len(precision),8)])
        if i==0:
            for peer in (0,1,len(keys)):
                _,b,a,r=branch(precision[peer],site)
                signals=head.raw(lift(seen,b,a,r))
                independent=(signals[:,20:]-(signals[:,:20].mean(1)+
                                  head.raw(full).sum(1)/52.-head.raw(full).mean(1))[:,None]).mean(0)
                np.testing.assert_allclose(pred[peer],independent,atol=2e-9,rtol=0)
        result.append(pred)
    values=np.stack(result,axis=1)
    assert values.shape==(len(operators),7,len(task))and np.isfinite(values).all()
    with np.load(DEST/(key+'.npz'))as old:
        residual=float(abs(values[i]-old['quiet']).max())
        assert residual<1e-8
        np.testing.assert_array_equal(values[i]>0,old['quiet']>0)
    save(f,n=len(task),resid=residual,packed=np.packbits(values>0,axis=-1,bitorder='little'),index=i)
    return len(task),residual,len(values)


def run(workers):
    start=time.monotonic()
    arrays=panel();ledger=[]
    with ProcessPoolExecutor(workers)as pool:
        for ds,ks in arrays.items():
            prior=tuple(arrays['Lee1_test'])if ds=='Lee2_test'else ()
            jobs=[(ds,tuple(ks),i,prior)for i in range(len(ks))]
            stats=[]
            for j,rec in enumerate(pool.map(predict,jobs)):
                stats.append(rec)
                if j%20==0:print(ds,j+1,round(time.monotonic()-start),flush=True)
            v=dict(dataset=ds,trials=sum(q[0]for q in stats),worst=max(q[1]for q in stats),
                   outputs=sum(q[0]*q[2]*7 for q in stats),
                   **aggregate([HERE/(k+'.npz')for k in ks]))
            print(ds,v['trials'],v['worst'],v['outputs'],flush=True)
            ledger.append(v)
    tab(631,'seal',ledger)


def sealed():
    ledger=pd.read_csv(ROOT/'results/S631/seal.csv').set_index('dataset')
    for ds,ks in panel().items():
        assert aggregate([HERE/(k+'.npz')for k in ks])==ledger.loc[ds,['files','size','sha256']].to_dict()
        yield ds,ks


if __name__=='__main__':run(int(sys.argv[1]))
