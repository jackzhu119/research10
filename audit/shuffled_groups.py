"""S742. Blind packaging of original MOABB outputs. Never import targets."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
import numpy as np,pandas as pd
from first_order import ROOT,BASE,tab
from typing_packets import digest
from rotation_decomposition import save
import moabb_source as bn
import grenoble as fr
from waveform_groups import propose

ROOTS=(bn.NATIVE,fr.NATIVE)
STUDIES=tuple(bn.SETS)+tuple(fr.SETS)
OUT=BASE/'s742groups'


def sources():
    jobs=[(g,bn.path(bn.NATIVE,g,i,s),i,s)for g,i,s in bn.sessions()]
    jobs.extend((g,fr.path(fr.NATIVE,g,i),i,0)for g,i in fr.sessions())
    assert len(jobs)==151
    return jobs


def path(j):
    return OUT/f'anonymous_{j:03}.npz'


def check_inputs():
    items=sources()
    u=[p for g,p,i,s in items if g in bn.SETS]
    a=pd.read_csv(ROOT/'results/S686/seal.csv').set_index('kind').loc['native']
    assert digest(u)==a.to_dict()and len(u)==48
    fr.verify(fr.NATIVE,693,'epochs')


def permutation(j,n):
    return np.random.default_rng([742,j]).permutation(n)


def prepared(j):
    g,file,i,s=sources()[j]
    with np.load(file)as z:
        x=z['x']
        if g in bn.SETS:
            group_size=int(z['n'])*int(z['R'])
            k,r=divmod(len(x),group_size)
            assert not r
        else:
            k=len(np.unique(z['block']))
    assert x.ndim==3 and x.shape[-1]in (103,128)and x.shape[1]in (8,16)
    assert 5<=k<=len(x)
    return x[permutation(j,len(x))],k


def split(data,k):
    # Neither filenames nor session order enter the numerical code.
    packs={}
    for label,lag in [('lag',True),('sync',False)]:
        r=propose(data,k,5,lag)
        for key,q in r.items():packs[label+'_'+key]=q
    return packs


def one(j):
    if path(j).exists():return j,'already frozen'
    x,k=prepared(j)
    z=split(x,k)
    save(path(j),count=k,shape=np.array(x.shape),**z)
    return j,len(x)


def run(n):
    check_inputs()
    v=sources()
    jobs=sorted(range(len(v)),key=lambda j:-v[j][1].stat().st_size)
    with ProcessPoolExecutor(n)as pool:
        tasks=[pool.submit(one,j)for j in jobs]
        for k,t in enumerate(as_completed(tasks)):
            j,count=t.result()
            print(k+1,len(v),j,count,flush=True)


def seal():
    return [dict(panel=g,**digest([path(j)for j,t in enumerate(sources())if t[0]==g]))for g in STUDIES]


def freeze():
    check_inputs()
    rows=[]
    for g in STUDIES:
        total=0;groups=0;records=0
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
            total+=n;groups+=k;records+=1
        rows.append(dict(panel=g,records=records,input_epochs=total,intended_groups=groups,
                         unordered_pairs=sum(int(np.prod([n,n-1]))//2 for n in counts(g))))
    tab(742,'inputs',rows);tab(742,'seal',seal())
    print(pd.DataFrame(rows).to_string(index=False))


def counts(g):
    for j,entry in enumerate(sources()):
        if entry[0]==g:
            with np.load(path(j))as z:yield int(z['shape'][0])


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:run(int(sys.argv[1]))
