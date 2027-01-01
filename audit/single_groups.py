"""S744. Apply the immutable S742 grouping to independent Pz windows."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
import mne
import numpy as np
import pandas as pd
from shuffled_groups import BASE,ROOT,save,digest,tab,split
import matrix_views as mv
import bciaut_parse as au

STUDIES=('bciaut','celik')
OUT=BASE/'s744groups'


def path(j):
    return OUT/f'anonymous_{j:03}.npz'


def sources():
    items=[('bciaut',au.name(p,s),p,s)for p in range(2,16)for s in range(1,8)]
    items.extend(('celik',mv.name(mv.CB,p,1,'cal'),p,1)for p in range(2,23)if p!=4)
    assert len(items)==118
    return items


def check_inputs():
    assert mne.__version__=='1.11.0'
    mv.seal(mv.CB,True)
    au.check('signals')


def permutation(j,n):
    return np.random.default_rng([744,j]).permutation(n)


def prepared(j):
    g,file,_,_=sources()[j]
    if g=='bciaut':
        rate,k=250,50
        with np.load(au.VIEWS/file)as z:raw=z['test_pz']
        assert raw.shape[1]==350 and len(raw)%400==0
    else:
        rate,k=300,100
        with np.load(mv.STORE/'wave'/file)as z:pz=z['pz']
        with np.load(mv.STORE/'onset'/file)as z:
            assert z['rate']==rate
            idx=z['t'][:,None]+np.arange(-60,300)
        assert idx.shape==(1000,360)and idx.min()>=0 and idx.max()<len(pz)
        raw=pz[idx]
    v=raw.astype(float)
    v-=v[:,:rate//5].mean(1,keepdims=True)
    x=mne.filter.resample(v,up=128,down=rate,npad='auto',method='fft',verbose=False)
    assert x.shape==(len(raw),round(raw.shape[1]*128/rate))
    return x[permutation(j,len(x)),None,:],k


def one(j):
    if path(j).exists():return j,'sealed'
    x,k=prepared(j)
    q=split(x,k)
    save(path(j),count=k,shape=np.array(x.shape),**q)
    return j,len(x)


def run(n):
    check_inputs()
    v=sources()
    jobs=sorted(range(len(v)),key=lambda j:-prepared(j)[0].shape[0])
    with ProcessPoolExecutor(n)as pool:
        tasks=[pool.submit(one,j)for j in jobs]
        for k,t in enumerate(as_completed(tasks)):print(k+1,len(v),*t.result(),flush=True)


def seal():
    return [dict(panel=g,**digest([path(j)for j,t in enumerate(sources())if t[0]==g]))for g in STUDIES]


def freeze():
    check_inputs()
    rows=[]
    for g in STUDIES:
        total=0;groups=0;records=0;pairs=0
        for j,entry in enumerate(sources()):
            if entry[0]!=g:continue
            x,k=prepared(j)
            with np.load(path(j))as q:
                n=len(x);assert q['count'].item()==k and tuple(q['shape'])==x.shape
                for t in ('lag','sync'):
                    assert q[t+'_edges'].shape==(n-1,2)
                    wt=q[t+'_weight']
                    assert wt.shape==(n-1,) and np.all(wt[1:]<=wt[:-1])and np.isfinite(wt).all()
                    assert len(np.unique(q[t+'_group']))==k and set(q[t+'_fold'])==set(range(5))
            total+=n;groups+=k;records+=1;pairs+=n*(n-1)//2
        rows.append(dict(panel=g,records=records,input_epochs=total,intended_groups=groups,
                         unordered_pairs=pairs))
    tab(744,'inputs',rows);tab(744,'seal',seal())
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(int(sys.argv[1]))
