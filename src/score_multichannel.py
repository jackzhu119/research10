"""Score S527 after freezing. All windows including zero variation contribute."""
import numpy as np
import pandas as pd
from fit_multichannel import OUT,SIG,restored
from first_order import ROOT,tab
from typing_packets import digest
from pooled_epochs import INP,KEY,load,CHECK
from fit_views import COMMON
from verify_pooled_epochs import match,physical,original
from multichannel_overlap import flat_intersections
from score_held_overlap import run as evaluate,MODES


def triples(a,n):
    # One integer per ordered pair and offset, compact for constant segments.
    if not len(a):return np.empty(0,np.int64)
    return (a[:,0].astype(np.int64)*n+a[:,1])*240+a[:,2]


def check(r):
    f=r.file
    c=load('clock',f)
    t=c['t'][c['valid']];g=c['group'][c['valid']]
    n=len(t)
    with np.load(SIG/f'{f:03d}.npz')as a:x=a['four']
    z=np.ptp(x,axis=1)==0
    for name in ('recorded','permuted'):
        active=name=='recorded'
        v,b,w=restored(f,name)
        e,_,_=original(f,name)
        # Work in restored chronological indices to compare *the same* edges.
        with np.load(KEY/f'{f:03d}.npz')as a:key=a[name]
        with np.load(INP/name/f'{f:03d}.npz')as a:pz=a['samples'][np.argsort(key)]
        truth=physical(t,240)if active else np.empty((0,3),int)
        a0=flat_intersections(pz,e)
        a1=flat_intersections(pz,truth)
        # S524 had complete sensitivity across files. Check again per file.
        expected=triples(truth,n);i=triples(e,n);j=triples(v,n)
        assert np.isin(expected,i,kind='table').all() if len(expected)else True
        h=int(np.isin(j,expected).sum())
        assert np.isin(j,i,kind='table').all()if len(j)else True
        yield dict(arm=name,file=f,phase=r.phase,mode=r.mode,events=n,flat_pz=z[:,COMMON.index('Pz')].sum(),
             flat_four=z.all(1).sum(),expected=len(expected),pz_false=len(i)-len(expected),
             pz_false_both_constant=a0-a1,true=h,extra=len(j)-h,miss=len(expected)-h,
             components=int(b.max(initial=-1)+1),unresolved=(w<0).sum(),
             **match(g,t,b,w))


def audit():
    graphs=pd.read_csv(ROOT/'results/S527/graphs.csv').set_index('view')
    for name,p in [('input',SIG),('recorded',OUT/'recorded'),('permuted',OUT/'permuted')]:
        assert digest(list(p.glob('*.npz')))==graphs.loc[name].to_dict()
    d=pd.read_csv(CHECK/'files.csv')
    rows=[]
    for v in d.itertuples():rows.extend(check(v))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'graph_check.csv.gz',index=False)
    checks=[]
    for arm,t in z.groupby('arm'):
        for phase,mode,b in [('all','both',t),*((a,b,q)for (a,b),q in t.groupby(['phase','mode']))]:
            checks.append(dict(arm=arm,phase=phase,mode=mode,files=len(b),nonempty=(b.events>0).sum(),
                    **b.iloc[:,4:].sum().to_dict()))
    tab(527,'agreement',checks)
    print(pd.DataFrame(checks).query("phase=='all'").to_string(index=False),flush=True)
    evaluate(OUT,527,{k:v for k,v in MODES.items()if k in ['recorded','permuted','component_held','protocol_held']})


if __name__=='__main__':audit()
