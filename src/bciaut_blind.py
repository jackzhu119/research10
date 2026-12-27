"""S551. No labels, ordinal IDs or challenge train/test membership at graph construction."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from first_order import BASE,ROOT,tab
from bciaut_forecast import PHASES,OUT,JOBS,VIEWS,name,verify,reference,digest
from rotation_decomposition import save
from waveform_overlap import compatible,partition
from varying_overlap import varying
from epoch_reference import preserve
from safe_epochs import allocate

MODES=['whole','prefix','shared','independent','permuted']


def baseline(x):
    return (x-x[:,:50].mean(axis=1,keepdims=True)).astype(np.float32)


def synthetic(f,phase,rng):
    """Shared noise reuses the non-Pz reference. No test labels needed."""
    a=reference(f,phase)
    t=a['clock'].copy()
    t+=a['block']*(t.max()+350)
    raw=rng.standard_normal(t.max()+350)
    return raw[t[:,None]+np.arange(350)]


def inputs(p,v):
    f=name(p,v)
    rng=np.random.default_rng([551,p,v,3])
    with np.load(VIEWS/f)as a:
        x=[a[k+'_pz']for k in PHASES]
    permute=np.concatenate([preserve(y,[550,p,v,j])for j,y in enumerate(x)])
    recorded=baseline(np.concatenate(x))
    shared=np.concatenate([synthetic(f,k,rng) for k in PHASES])
    with np.load(OUT/'splits'/f)as a:permutation=a['permutation']
    arrays=[recorded,recorded[:,:300],baseline(shared),baseline(rng.standard_normal(recorded.shape)),baseline(permute)]
    assert np.array_equal(np.sort(permutation),np.arange(len(recorded)))
    return [np.ascontiguousarray(z[permutation])for z in arrays]


def infer(z):
    """Fixed waveform-only matcher. No tuning and no step supplied."""
    raw=compatible(z)
    edges=varying(z[:,:,None],raw)
    g,t=partition(len(z),edges)
    return dict(edges=edges,raw_count=np.int64(len(raw)),group=g,time=t)


def predict(job):
    p,v=job;f=name(p,v)
    data={}
    for mode,z in zip(MODES,inputs(p,v)):
        r=infer(z)
        data.update({mode+'_'+k:x for k,x in r.items()})
        if mode=='whole':
            data['component']=allocate(r['group'],5,[551,p,v,4])
    save(OUT/'blind'/f,**data)
    return len(data['whole_edges'])


def check():
    verify()
    h=digest(list((OUT/'blind').glob('*.npz')))
    assert pd.read_csv(ROOT/'results/S551/graphs.csv').iloc[0].to_dict()==h


def graphs(f):
    with np.load(OUT/'splits'/f)as z:order=z['permutation']
    h=np.argsort(order)
    data={}
    with np.load(OUT/'blind'/f)as z:
        for mode in MODES:
            e=z[mode+'_edges'].astype(int)
            e[:,:2]=order[e[:,:2]]
            data[mode]=dict(edges=e,group=z[mode+'_group'][h],time=z[mode+'_time'][h],raw=int(z[mode+'_raw_count']))
        part=z['component'][h]
    return data,part


def run(pilot=False):
    if not pilot:verify()
    jobs=JOBS[:7]if pilot else JOBS
    total=0
    with ProcessPoolExecutor(3)as pool:
        for j,n in enumerate(pool.map(predict,jobs),1):
            total+=n
            if j%7==0:print('combined visits',j,total,flush=True)
    if not pilot:
        h=digest(list((OUT/'blind').glob('*.npz')))
        assert h['files']==105
        tab(551,'graphs',[h]);print(h)


if __name__=='__main__':run('pilot'in sys.argv)
