"""Observed and identifiable physical support for S529."""
import numpy as np
import pandas as pd
from first_order import ROOT,tab
from train_varying import OUT,load,CHECK,SIG,digest
from varying_overlap import varying
from verify_pooled_epochs import physical,match
from score_multichannel import triples
from score_held_overlap import run as evaluate,MODES


def score(r):
    f=r.file
    with np.load(SIG/f'{f:03d}.npz')as a:x=a['four']
    z=load('clock',f)
    t=z['t'][z['valid']];g=z['group'][z['valid']];n=len(x)
    ix=physical(t,240)
    for name in ['recorded','permuted']:
        ok=ix if name=='recorded'else np.empty((0,3),int)
        identified=varying(x,ok)
        with np.load(OUT/name/f'{f:03d}.npz')as a:e,b,w=a['edges'],a['group'],a['time']
        i=triples(identified,n);a=triples(e,n)
        good=np.isin(a,i).sum()
        yield dict(arm=name,phase=r.phase,mode=r.mode,file=f,files_with_data=int(n>0),events=n,
                 physical=len(ok),informative=len(i),matched=good,extra=len(a)-good,
                 missed=len(i)-good,isolated=int((np.bincount(b)==1).sum()),unresolved=int((w<0).sum()),
                 **match(g,t,b,w))


def audit():
    d=pd.read_csv(CHECK/'files.csv')
    graphs=pd.read_csv(ROOT/'results/S529/graphs.csv').set_index('view')
    for name in ['recorded','permuted']:
        assert digest(list((OUT/name).glob('*.npz')))==graphs.loc[name].to_dict()
    z=pd.DataFrame([u for r in d.itertuples()for u in score(r)])
    z.to_csv(OUT/'graph_metrics.csv.gz',index=False)
    rows=[]
    for tag,s in z.groupby('arm'):
        for phase,mode,q in [('all','both',s),*((a,b,t)for (a,b),t in s.groupby(['phase','mode']))]:
            rows.append(dict(arm=tag,phase=phase,mode=mode,files=len(q),**q.iloc[:,4:].sum().to_dict()))
    tab(529,'agreement',rows)
    print(pd.DataFrame(rows).query("phase=='all'").to_string(index=False),flush=True)
    evaluate(OUT,529,{k:v for k,v in MODES.items()if k in ['recorded','permuted','component_held','protocol_held']})


if __name__=='__main__':audit()
