"""S510. Prepare separated, shuffled waveform bags before any calls."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from first_order import BASE,tab
from language_inputs import AUDIT,DATA
from cadence_blind import control
from rotation_decomposition import save

V=BASE/'s510views'
KEY=BASE/'s510keys'
CALL=BASE/'s510out'


def digest(paths):
    h=sha256();size=0
    for f in sorted(paths):
        b=f.read_bytes()
        h.update(sha256(b).digest());size+=len(b)
    return dict(files=len(paths),size=size,sha256=h.hexdigest())


def raw_control(x,edges):
    q=edges-edges[0]
    rng=np.random.default_rng([510,1,256])
    indices=np.concatenate([rng.permutation(np.arange(j,k))for j,k in zip(q,q[1:])])
    assert np.array_equal(np.sort(indices),np.arange(x.shape[1]))
    y=x[:,indices]
    for a,b in zip(q,q[1:]):
        np.testing.assert_array_equal(np.sort(x[:,a:b]),np.sort(y[:,a:b]))
    return y


def make(job):
    index,name,n,delta=job
    rng=np.random.default_rng([510,2,index])
    folder=DATA
    with np.load(folder/'wave'/(name+'.npz'))as z:X=z['raw'];A=z['coarse']
    with np.load(folder/'clock'/(name+'.npz'))as z:
        t=z['tick'];ok=z['ok'];p=z['trial']
    edges=np.ceil(np.arange(-4,13)*256/20).astype(int)
    assert len(X)==len(A)==ok.sum()and A.shape[1:]==(16,8)
    dossier=[];signals={};keys={};prior=dict(delta=np.int32(delta),edges=edges)
    for j in range(n):
        tt=t[p==j]
        pick=(p[ok]==j)
        pos=np.where(ok[p==j])[0]
        count=len(pos)
        q=tt[pos]
        assert np.all(np.diff(pos)==1)
        dossier.append(dict(index=index,trial=j,n=len(tt),kept=count,start=pos[0]if count else -1,
                            end=pos[-1]if count else -1))
        if count<2:continue
        perm=rng.permutation(count)
        raw=X[pick][perm]
        recorded=A[pick][perm]
        mixed=np.stack([recorded[rng.permutation(count),b]for b in range(recorded.shape[1])],axis=1)
        gaussian,separate=control(q,perm,256,8,rng)
        for field,value in dict(real=recorded,mix=mixed,white=gaussian,separate=separate,
                                native=raw,scrambled=raw_control(raw,edges)).items():
            signals[f'{j}_{field}']=value
        keys[f'{j}_perm']=perm
        keys[f'{j}_tick']=q
    f=f'{index:03d}.npz'
    save(V/'signals'/f,**signals)
    save(V/'baseline'/f,**prior)
    save(KEY/'timing'/f,**keys)
    return dossier


def run():
    d=pd.read_csv(AUDIT/'files.csv').sort_values('key').reset_index(drop=True)
    d['index']=d.index
    assert len(d)==105
    hist={}
    for r in d.itertuples():
        with np.load(DATA/'clock'/(r.key+'.npz'))as z:
            t=z['tick'];p=z['trial']
        hist[r.Index]=np.diff(t)[np.diff(p)==0]
    jobs=[]
    for r in d.itertuples():
        ids=d.index[(d.person!=r.person)&(d.condition==r.condition)&(d.phase==r.phase)]
        assert len(ids)>0
        q=int(np.rint(np.median(np.concatenate([hist[j]for j in ids]))))
        jobs.append((r.Index,r.key,r.trials,q))
    with ProcessPoolExecutor(3)as pool:
        z=pd.DataFrame([s for a in pool.map(make,jobs)for s in a])
    z=z.merge(d[['index','phase','condition','person','key','run']],on='index',validate='many_to_one')
    check=pd.read_csv(AUDIT/'packets.csv')
    assert len(z)==len(check)==2344
    cols=['key','trial','n','kept']
    for v in [check,z]:v.sort_values(['key','trial'],inplace=True)
    np.testing.assert_array_equal(z[cols].to_numpy(),check[cols].to_numpy())
    z.drop(columns=['key']).to_csv(KEY/'packets.csv',index=False)
    tab(510,'sealed_inputs',[dict(group=k,**digest(list(p.glob('*.npz'))))for k,p in
                           [('waves',V/'signals'),('references',V/'baseline'),('order',KEY/'timing')]])
    rows=[]
    for (phase,tag),x in z.groupby(['phase','condition']):
        rows.append(dict(phase=phase,tag=tag,people=x.person.nunique(),annotated=len(x),
            empty=x.n.eq(0).sum(),one=x.n.eq(1).sum(),cropped=(x.n!=x.kept).sum(),
            supported=x.kept.sum(),all_events=x.n.sum(),eligible=x.kept.ge(2).sum(),partial_eligible=((x.n>x.kept)&(x.kept>=2)).sum()))
    tab(510,'coverage',rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':run()
