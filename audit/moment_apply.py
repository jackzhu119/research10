"""S628-629. Freeze scores and offsets separately before linking hand truth."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json,numpy as np,pandas as pd
from moment_fit import model
from bipolar_fit import names,MOTOR,ROOT,BASE,tab,digest
from bipolar_centroid import covariances,restrict
from bipolar_seal import MASKS,sealed,TARGET,VIEWS,CHECK,FULL,DEST,subset,measured,hashlist
from rotation_decomposition import save
from typing_packets import digest as aggregate

OUT=BASE/'s628blind'


@lru_cache(None)
def heads():
    m=model()
    return tuple(m.retain(names(i))for i in MASKS)


def compare(task,quiet,channels,old):
    # Covariances from retained physical leads only. Check against edge restriction.
    if quiet is not None:assert len(quiet)==20
    arrays=np.concatenate([quiet,task])if quiet is not None else task
    z=covariances(measured(arrays,subset(channels,MOTOR)))
    new=[];alignment=0.
    for mask,h in zip(MASKS,heads()):
        keep=names(mask)
        direct=covariances(measured(arrays,subset(channels,keep)))
        projected=restrict(z,MOTOR,keep)
        alignment=max(alignment,float(np.max(abs(direct-projected))))
        new.append(h.raw(direct).mean(0))
    assert alignment<1.e-8
    val=np.stack(new)
    if quiet is not None:
        rest,zero=val[:,:20],val[:,20:]
        bias=rest.sum(1)/52.
    else:
        zero=val;bias=np.zeros(len(MASKS))
    assert np.isfinite(zero).all()and np.isfinite(bias).all()
    out=dict(zero=np.concatenate([zero[None],old['zero']],axis=0))
    if quiet is not None:
        t=old['zero']-old['ready']
        np.testing.assert_allclose(np.ptp(t,axis=-1),0,atol=1.e-9)
        offsets=np.r_[bias[None,:],t.mean(2)]
        out.update(shift=offsets,ready=np.concatenate([(zero-bias[:,None])[None],old['ready']],axis=0))
        np.testing.assert_allclose(out['zero']-out['shift'][:,:,None],out['ready'],atol=1e-10)
    return out,alignment


def base_item(k):
    f=VIEWS/'inputs'/(k+'.npz')
    assert digest(f)==json.loads((CHECK/(k+'.json')).read_text())['inputs']
    with np.load(f)as z,np.load(TARGET/(k+'.npz'))as old:
        out,err=compare(z['task'],z['rest'],FULL,old)
    with np.load(DEST/(k+'.npz'))as g:
        np.testing.assert_allclose(out['zero'][2,0],g['seven_zero'],atol=2e-9)
        np.testing.assert_allclose(out['ready'][2,0],g['keep'],atol=2e-9)
        out.update(wide_zero=g['zero'],wide_ready=g['wide'])
        assert np.ptp(g['zero']-g['wide'])<1.e-10
    file=OUT/'base'/(k+'.npz')
    save(file,**out)
    return file,len(out['zero'][0,0]),err


def tess(d):
    from multiday_blind import prepared,verified,sealed as extra_sealed
    records=prepared(d)
    assert records.code.is_unique
    lookup={r.code:r for r in records.itertuples()}
    for r,u in extra_sealed(d):
        data=[verified(lookup[a])for a in r.records.split()]
        channels=list(data[0]['channels'])
        assert all(list(t['channels'])==channels for t in data)
        q=None
        if d>1:
            row=lookup[r.quiet]
            assert row.end_time<=r.first_time and row.person==r.person
            a=verified(row)
            assert list(a['channels'])==channels
            q=a['post']
        task=np.concatenate([t['execution']for t in data])
        prior={k:u['bipolar_'+k]for k in (['zero']if d==1 else ['zero','ready'])}
        new,err=compare(task,q,channels,prior)
        file=OUT/'tess'/(r.code+'.npz')
        save(file,**new)
        yield file,len(task),err


def report(ds,rows):
    files=[w[0]for w in rows]
    d=dict(dataset=ds,**aggregate(files),trials=sum(w[1]for w in rows),worst=max(w[2]for w in rows))
    print(ds,len(files),d['trials'],d['worst'],flush=True)
    return d


def seal():
    ledger=[]
    with ProcessPoolExecutor(2)as ex:
        for ds,ks in sealed():
            ledger.append(report(ds,list(ex.map(base_item,ks))))
    for d in [1,2,3,4]:
        ledger.append(report(f'TESS{d}',list(tess(d))))
    tab(628,'seal',ledger)


def locked():
    g=pd.read_csv(ROOT/'results/S628/seal.csv').set_index('dataset')
    for ds,ks in sealed():
        sources=[OUT/'base'/(k+'.npz')for k in ks]
        assert aggregate(sources)==g.loc[ds,['files','size','sha256']].to_dict()
        yield ds,ks
    # Reading a different cohort must not depend on a TESS metadata file.
    from multiday_blind import sealed as extra_sealed
    for d in [1,2,3,4]:
        ds=f'TESS{d}'
        rows=[r for r,_ in extra_sealed(d)]
        assert aggregate([OUT/'tess'/(r.code+'.npz')for r in rows])==g.loc[ds,['files','size','sha256']].to_dict()
        yield ds,rows


if __name__=='__main__':seal()
