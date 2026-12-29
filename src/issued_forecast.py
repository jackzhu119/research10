"""S618. Record both decisions using only the first half of each run."""
from itertools import combinations
import numpy as np
import pandas as pd
from opportunity import Counts,compare
from feedback_consistency import HERE
from tess_features import prepared,BASE,ROOT,tab,hashfile

DEST=BASE/'s618prefix'
SRC=BASE/'s208/terminal.csv.gz'


def files(portion):
    if portion not in ('head','tail','full'):raise ValueError('Unknown slice')
    def section(n):return {'head':slice(0,n//2),'tail':slice(n//2,n),'full':slice(n)}[portion]
    assert hashfile(SRC)=='d98a20db01cb20049676a03cd1ba3b35b1830f7cdb30a66cadade40b0d1d4087'
    q=pd.read_csv(SRC)
    assert len(q)==69279 and q.unresolved.sum()==1
    for (ds,i,run),g in q.groupby(['series','person','run']):
        a=g.sort_values('position')
        assert (a.position.values==np.arange(len(a))+1).all()
        part=a.iloc[section(len(a))]
        y=part.label.to_numpy(int);u=part.result.to_numpy(int)
        key=f'{ds}-{i}-{run}'
        yield ds,i,0,key,y,u,bool(a.unresolved.any())
    for d,label in enumerate(['TESSmain','TESScrossover','TESSsingle','TESSsci'],1):
        a=prepared(d)
        for r in a[a.kind=='online'].itertuples():
            with np.load(HERE/f'd{d}'/(r.code+'.npz'))as z:
                sel=section(r.n_kept)
                y=z['y'][sel].astype(int)+1
                u=z['choice'][sel].astype(int)+1
            yield label,r.person,r.day,r.code,y,u,False


def view(portion):
    out=[]
    for series,i,day,key,y,u,cut in files(portion):
        assert set(y)<={1,2}and set(u)<={-1,0,1,2}and len(y)==len(u)>0
        pending=u<0
        if pending.any():
            assert cut and series.startswith('Shin')and pending.sum()==1
        out.append(dict(series=series,i=i,day=day,key=key,n=len(y),hits=int(np.sum(y==u)),
            wrong=int(np.sum((u>0)&(y!=u))),timeout=int(np.sum(u==0)),unresolved=int(pending.sum()),cut=cut))
    r=pd.DataFrame(out)
    assert r.key.is_unique
    return r


def finish(r,mode):
    if mode=='known':return r[~r.cut]
    assert mode in ('hit','wrong','silent')
    z=r[r.series.str.startswith('Shin')].copy()
    z[dict(hit='hits',wrong='wrong',silent='timeout')[mode]]+=z.unresolved
    return z


def pair_table(r):
    out=[]
    for (series,i,day),g in r.groupby(['series','i','day']):
        items=[]
        for row in g.sort_values('key').itertuples():
            a=Counts(row.hits,row.wrong,row.timeout)
            assert a.n==row.n
            items.append((row.key,a))
        for (x,a),(y,b)in combinations(items,2):
            status=compare(a,b)
            decision=0
            if status=='reversal':
                decision=1 if a.hits*b.n>b.hits*a.n else -1
                assert decision*(a.hits*b.issued-b.hits*a.issued)<0
            out.append(dict(series=series,i=i,day=day,a=x,b=y,comparison=status,take_first=decision))
    return pd.DataFrame(out)


def lock():
    DEST.mkdir(exist_ok=True)
    head=view('head')
    head.to_csv(DEST/'head.csv',index=False)
    pairs=pd.concat([pair_table(finish(head,k)).assign(sensitivity=k)for k in ['known','hit','wrong','silent']],ignore_index=True)
    pairs.to_csv(DEST/'pairs.csv',index=False)
    summary=pairs[pairs.sensitivity=='known'].groupby('series').agg(
        people=('i','nunique'),pairs=('a','size'),conflicts=('take_first',lambda x:x.abs().sum())).reset_index()
    summary['head']=hashfile(DEST/'head.csv')
    summary['choices']=hashfile(DEST/'pairs.csv')
    tab(618,'seal',summary)
    print(summary.iloc[:,:4].to_string(index=False),flush=True)


if __name__=='__main__':lock()
