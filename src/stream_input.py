"""Common validated inputs for chronological, outcome-blind transfer."""
from pathlib import Path
import json
import numpy as np
from public_files import ROOT
from null_projection import split
from reconstruct import FIRST,LAST
from transport_replay import ledger

STRICT=np.arange(-20,-2)-FIRST
STEP=1-FIRST
assert (STRICT[0]+FIRST)*40-160==-960 and (STRICT[-1]+FIRST)*40==-120

def stieger(base,people,visits,posterior=False):
    for p in people:
        for v in visits:
            file=f'V{v:02d}/S{p:02d}.npz'
            with np.load(base/'spectral'/file) as q:
                k=q['keys'];assert q['first']==FIRST and q['last']==LAST
                idx=np.where(k[:,1]==3)[0]
                assert len(idx)==150
                amp=np.sqrt(q['power'][idx]);k=k[idx]
            if posterior:
                with np.load(base/'posterior'/file) as q:
                    assert q['first']==FIRST and q['sensors'].tolist()==['P3','P4','PZ','POZ']
                    np.testing.assert_array_equal(q['keys'],k)
                    amp=np.concatenate([amp,np.sqrt(q['power'])],axis=-1)
            for b,ids in enumerate(np.split(np.arange(150),2),1):
                z=k[ids]
                assert np.all(np.diff(z[:,0])==1) and np.array_equal(z[:,2]-z[0,2],np.arange(75)//25)
                assert np.all(z[:,6]%40==0)
                tags=dict(person=p,visit=v,task='MI',block=b,dataset='early' if v<=4 else 'later')
                yield tags,amp[ids],z[:,4],z[:,5],z[:,6]//40,25

def forenzo(base):
    src,meta=ledger(ROOT/'results/S27/source.csv')
    for e in meta[(meta.axis=='2D')&(meta.status=='usable')].itertuples():
        g=src[(src.person==e.person)&(src.session==e.visit)&(src.axis=='2D')&(src.task==e.task)].sort_values('native_run')
        assert len(g)==3
        parts=[];cmd=[];edges=[];steps=[]
        for f in g.itertuples():
            path=base/'ferspec'/f'P{e.person:02d}'/(Path(f.source).stem+'.npz')
            assert json.loads(path.with_suffix('.json').read_text())['sha256']==f.sha256
            with np.load(path) as a:
                assert a['first']==FIRST and a['task']==e.task
                assert a['channels'].tolist()==['C3','C4','P3','P4','PZ','POZ']
                amp=np.sqrt(a['power'])
                parts.append(np.pad(amp,((0,0),(0,LAST+STEP-amp.shape[1]),(0,0)),constant_values=np.nan))
                assert np.all(a['duration']%40==0)
                cmd.append(a['command']);edges.append(a['edge']);steps.append(a['duration']//40)
        assert len(parts[1])==len(parts[2])==25
        tags=dict(person=e.person,visit=e.visit,task=e.task,block=1,dataset='Forenzo')
        yield tags,np.concatenate(parts),np.concatenate(cmd),np.concatenate(edges),np.concatenate(steps),len(parts[0])

def heldout(base):
    _,test=split()
    yield from stieger(base,test,range(1,5),True)
    yield from stieger(base,test,range(5,12))
    yield from forenzo(base)

def known(tags):
    if tags['dataset']!='Forenzo':return 'MI','H'
    return ('sum' if tags['task']=='MIOSA' else tags['task']),'own'

def packet(a,y,n,i):
    return y[i],a[i,STEP:STEP+n[i]]
