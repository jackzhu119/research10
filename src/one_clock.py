"""Transfer the two measured memory regimes to one-axis tasks."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from clock_exit import Epochs
from exit_eval import cost,estimates,record,summary,write
from external_eval import blocks
from transport_replay import groups,ledger,controls
from public_files import ROOT
from stats_common import describe,holm
from continuous_clock import mapping,signflip
from scalp import LABELS
from reconstruct import FIRST
from controller import MAPS

FIXED={'P':('carry','P',0),'250fresh':('fresh','H',250),'750carry':('carry','H',750)}

def sources(base):
    names=['LR','UD']
    m=mapping()[:,[LABELS.index(v) for v in ['C3','C4']]]
    assert np.array_equal(m,np.asarray(MAPS['MI'])[:,:2])
    for f in sorted((base/'spectral').glob('V??/S??.npz')):
        p=int(f.stem[1:])
        with np.load(f) as data:
            assert data['first']==FIRST
            keys=data['keys']
            amp=np.sqrt(data['power'][:,1-FIRST:])
        for j,axis in enumerate(names):
            r=np.unique(keys[keys[:,1]==j+1,2])
            assert len(r)==6
            for selected in np.split(r,2):
                ids=np.flatnonzero(np.isin(keys[:,2],selected))
                k=keys[ids];n=k[:,6]//40
                assert np.array_equal(n*40,k[:,6]) and np.all(k[:,1]==j+1)
                run=k[:,2]-selected[0]+1
                y=1+(k[:,4]-1)%2
                u=np.where(k[:,5]==0,0,1+(k[:,5]-1)%2)
                x=[amp[i,:h]@m[j,:,None] for i,h in zip(ids,n,strict=True)]
                yield 'Stieger_'+axis,p,Epochs(run,y,n,x,0,1),u
    src,meta=ledger(ROOT/'results/S27/source.csv')
    for info,events,_ in groups(base,src,meta):
        axis=info['axis']
        if axis not in names:continue
        task='sum' if info['task']=='MIOSA' else info['task']
        r,s,a,y,u=zip(*events,strict=True)
        n=np.asarray(list(map(len,a)))
        x=[controls(z,task,axis) for z in a]
        yield 'Forenzo_'+axis,info['person'],Epochs(np.array(r),np.array(y),n,x,0,1,151 if task=="MI" else 226),np.array(u)
    for ds in ['Wang','Kim']:
        for info,runs in blocks(base,ds,ROOT/'results/S31/source'):
            axis=info['axis']
            if axis not in names:continue
            events=[v for row in runs for v in row]
            n,y,u=[np.array([v[key] for v in events]) for key in ['n','y','u']]
            x=[v['amp'][:,:2]@m[names.index(axis),:,None] for v in events]
            r=np.repeat([1,2,3],list(map(len,runs)))
            yield ds+'_'+axis,info['person'],Epochs(r,y,n,x,3 if ds=='Wang' else 0,1),u

def gather(base):
    data={}
    for ds,p,a,u in sources(base):
        assert np.isin(u,[0,1,2]).all()
        data.setdefault((ds,p),[]).append((a,u))
    for ds,count in [('Stieger',1196),('Forenzo',150),('Wang',None),('Kim',140)]:
        for axis in ('LR','UD'):
            q=[a for (d,p),g in data.items() if d==ds+'_'+axis for a,u in g]
            assert len(q)==(count or (48 if axis=='LR' else 16))
            if ds=='Stieger':assert sum(len(a.run) for a in q)==89700-int(axis=='LR')
    return data

def calibrate(job):
    ds,p,frames=job
    return ds,p,np.mean([cost(a) for a in frames],axis=0)

def test(job):
    ds,p,laws,frames=job
    laws={**laws,**FIXED}
    anchor='250fresh' if ds.startswith('Wang') else '750carry'
    return pd.concat([record(a,u,laws,ds,p,j,anchor=anchor) for j,(a,u) in enumerate(frames)],ignore_index=True)

def transfer(t):
    rows=[]
    for ds,g in t[t.edge>0].groupby('dataset'):
        accuracy=g.groupby(['person','model']).correct.mean().unstack()
        for method,base in [('250fresh','750carry'),('native','P')]:
            x=accuracy[method]-accuracy[base]
            main=ds.startswith('Wang')
            rows.append(dict(dataset=ds,method=method,base=base,primary=main,
                          exact=signflip(x) if main else np.nan,**describe(x)))
    tests=pd.DataFrame(rows)
    assert tests.primary.sum()==4
    tests.loc[tests.primary,'holm']=holm(tests.loc[tests.primary,'exact'])
    return tests

def run(base,dest,workers):
    data=gather(base)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        law,out=estimates(list(pool.map(calibrate,[(d,p,[a for a,u in g]) for (d,p),g in data.items()])))
        events=pd.concat(pool.map(test,[(d,p,law[d,p],g) for (d,p),g in data.items()]),ignore_index=True)
    out.update(summary(events,lambda *args:False,lambda d:d.startswith('Wang')))
    out['transfer']=transfer(events)
    dest.mkdir(exist_ok=True,parents=True)
    for key,d in out.items():d.to_csv(dest/(key+'.csv'),index=False)
    print(out['minima'].query('overall and order=="native"').round(5).to_string(index=False))
    print(out['scores'].pivot(index='dataset',columns='model',values='correct').round(4).to_string())
    print(out['transfer'].query('primary')[['dataset','method','base','estimate','lo','hi','positive','holm']].round(5).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
