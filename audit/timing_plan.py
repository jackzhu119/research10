"""S692. Verify protected and proximal coverage before any new fits."""
import numpy as np,pandas as pd
from timing_crossover import allocate,exclude
from matched_design import record,REPS,ROOT,BASE,path,sessions,KINDS,SETS,save,seal,tab
from moabb_native import confirm
from concurrent.futures import ProcessPoolExecutor

SPLIT=BASE/'s692split'
TRAIN=BASE/'s692train'
READ=BASE/'s692read'


def plan(key):
    g,i,s=key
    r=record(*key);C=len(r['target']);L=r['n']*r['R']
    ids=np.arange(len(r['y']))//L
    assert ids[-1]==C-1
    jobs=[];rows=[]
    for j in range(REPS):
        loc=[692,list(SETS).index(g),i,s,j]
        bg,query,v,t=allocate(r,loc)
        assert (np.sort(t,1)[:,1:]-np.sort(t,1)[:,:-1]>=2).all()
        assert not np.intersect1d(query,v).size
        assert len(np.unique(query))==query.size and len(np.unique(v))==v.size
        for z in [query,v]:
            assert (ids[z]==np.arange(C)[None,:,None]).all()
            for field in ['code','y','run']:
                a=r[field][z]
                assert (a==a[:1]).all()
        role=r['y'][query]
        assert (role[:,:,0]==1).all() and (role[:,:,1:]==0).all()
        assert (r['y'][v].sum(2)==r['k']-1).all()
        train=np.flatnonzero(bg)
        assert len(train)>0 and set(r['y'][train])=={0,1}
        # Verify raw support independently with nearest-sample distances in sorted runs.
        close=0;leak=0
        for a in range(4):
            src=np.r_[train,v[a].ravel()]
            assert not np.intersect1d(src,query).size
            touched=exclude(r['run'],r['tick'],src,r['width'])
            for run in np.unique(r['run']):
                m=r['run']==run
                k=np.sort(r['tick'][src[m[src]]])
                q=r['tick'][m]
                where=k.searchsorted(q)
                other=np.minimum(abs(k[where.clip(max=len(k)-1)]-q),abs(k[(where-1).clip(min=0)]-q))<r['width']
                np.testing.assert_array_equal(touched[m],other)
            for h in range(2):
                if a==h:close+=int(touched[query[h]].sum())
                else:leak+=int(touched[query[h]].sum())
        assert not leak
        jobs.append((bg,query,v,t))
        rows.append(dict(dataset=g,mode=r['n'],plans=1,commands=C,models=len(KINDS)*4,
                      common=len(train),added=v[0].size,positive=int(r['y'][train].sum()+r['y'][v[0]].sum()),
                      held=query.size,pairs=2*C*(query.shape[2]-1),contacts=close,remote_contacts=leak))
    b,q,v,t=[np.stack(u)for u in zip(*jobs)]
    assert len(np.unique(q.reshape(REPS,-1),axis=0))==REPS
    save(path(SPLIT,*key),common=b,query=q.astype('i4'),source=v.astype('i4'),order=t.astype('i4'))
    return rows


def verify():
    confirm()
    assert seal(SPLIT)==pd.read_csv(ROOT/'results/S692/seal.csv').iloc[0].to_dict()


def main():
    confirm()
    with ProcessPoolExecutor(3)as pool:t=pd.DataFrame([v for a in pool.map(plan,list(sessions()))for v in a])
    r=t.groupby(['dataset','mode']).sum().reset_index()
    print(r.to_string(index=False))
    tab(692,'coverage',r)
    tab(692,'seal',[seal(SPLIT)])
    verify()


if __name__=='__main__':main()
