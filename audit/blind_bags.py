"""Run S489/S490 shuffled blind calls. Test annotations used only by separate scoring."""
import sys,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from brainform_raw import F,data,K
from whole_run_views import eeg
from bin_control import fixed_map,baseline,project
from periodic_order import forecast,common_word,apply_word
from first_order import BASE,tab
from rotation_decomposition import save

STORE=BASE/'s489out'


def panel():
    frame=pd.read_csv(F/'mapping.csv',keep_default_na=False)
    ok=frame.signal.astype(bool)&~frame.duplicate&~frame.source_duplicate
    primary=frame[ok&(frame.tag=='primary')]
    held=frame[ok&frame.tag.isin(['pilot','earlier','unmatched'])]
    assert set(held.clock).isdisjoint(primary.clock)and len(primary)==60
    assert not set(held.segment)&set(primary.segment)
    return primary,held


def name(r):
    return r.archive+'-'+str(r.idx).zfill(3)


def matrices(row,rng):
    # Only signal and positions from the target file are used to cut the epochs.
    # The blind solver never sees these sample offsets.
    path=F/row.archive/('%03d.npz'%row.idx)
    with np.load(path)as d:X=d['X'];t=d['t']
    x,q,p,inv=fixed_map(250)
    orig=t[:,None]+np.arange(x[0],x[-1])
    def routine(sensor):
        A=sensor[orig]
        E=baseline(A,q[4])
        R=baseline(A[:,p],q[4])
        if not np.array_equal(A,A[:,p][:,inv]):raise ValueError('inverse')
        return E,R
    raw,perm=routine(X[:,4])
    A=X[orig]
    u,m=project(A,q,True)
    v,k=project(A[:,p],q,True)
    np.testing.assert_array_equal(u,v);np.testing.assert_array_equal(m,k)
    w=rng.normal(size=len(X))
    white=baseline(w[orig],q[4])
    null=baseline(rng.normal(size=raw.shape),q[4])
    out=dict(raw=raw,permuted=perm,continuous=white,independent=null)
    if row.tag=='primary':
        z,sites=eeg(K,row.source)
        q0=pd.read_csv(F/'mapping.csv')
        offset=int(q0.loc[(q0.tag=='primary')&(q0.idx==row.idx),'offset'].item())
        with np.load(path)as d:low=int(d['original'][0]-offset-50)
        cropped=z[low:low+len(X)]
        out['release'],out['release_permuted']=routine(cropped[:,sites.index('Pz')])
    return out,t


def process(job):
    row,word=job
    key=name(row)
    dest=STORE/'blind'/(key+'.npz')
    if dest.is_file():return key
    rng=np.random.default_rng([489]+list(key.encode()))
    views,t=matrices(row,rng)
    out=dict(word=word)
    for label,W in views.items():
        perm=rng.permutation(len(W))
        # A target packet is a dense standalone signal array. Shuffle all 600
        # rows, including the first and last. No masks supplied on this path.
        pred=forecast(np.ascontiguousarray(W[perm]),word.copy())
        back=np.argsort(perm)
        v=pred['vote'][back]
        order=pred['route']
        touch=order is not None
        seq=np.full(len(W),-1,int)if not touch else perm[order]
        lag=np.full(len(W),-1,int)if not touch else pred['ticks'][back]
        for k,a in dict(order=seq,ticks=lag,vote=v,edge_count=pred['edges'],
                         ambiguity=pred['ambiguous'],shuffle=perm).items():
            out[label+'_'+k]=np.array(a)
    save(dest,**out)
    return key


def jobs():
    primary,held=panel()
    y={name(r):data(r)['trigger'][:,2].astype(int)for r in primary.itertuples()}
    frozen=common_word(list(y.values()))
    lookup={}
    for who in sorted(primary.unit.unique()):
        pool=[y[name(r)]for r in primary.itertuples()if r.unit!=who]
        lookup[who]=common_word(pool)
        np.testing.assert_array_equal(lookup[who],common_word(pool[:1]))
    return [(r,lookup[r.unit])for r in primary.itertuples(name='Trial')]+[
            (r,frozen)for r in held.itertuples(name='Trial')]


def run():
    # Named tuples created by pandas need a module-level serialization target.
    from types import SimpleNamespace
    data=[(SimpleNamespace(**r._asdict()),w)for r,w in jobs()]
    with ProcessPoolExecutor(3)as pool:
        done=list(pool.map(process,data))
    assert len(done)==len(set(done))==len(data)
    planned=[]
    for group in ['primary','earlier','unmatched','pilot']:
        names=sorted(name(r)for r,w in data if r.tag==group)
        h=hashlib.sha256()
        for key in names:
            with (STORE/'blind'/(key+'.npz')).open('rb')as f:h.update(hashlib.file_digest(f,'sha256').digest())
        planned.append(dict(source=group,files=len(names),predictions=h.hexdigest()))
    tab(489,'sealed',planned)
    print([(d['source'],d['files'])for d in planned])


if __name__=='__main__':run()
